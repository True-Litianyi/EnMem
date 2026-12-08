"""BFCL-SemanticShift benchmark: Symbolic rule verifiers vs continual System-1 routers."""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

from enmem.config import CompileConfig, EncoderConfig
from enmem.model_runner import System1Encoder, encode_candidate_record
from enmem.routing import SemanticKernelFastChannel
from enmem.stages import compile_stage, evaluate_split, fit_temperature
from enmem.utils import load_jsonl, set_seed

MUTATION_VERBS = (
    "book",
    "buy",
    "order",
    "pay",
    "send",
    "transfer",
    "create",
    "delete",
    "update",
    "post",
    "reserve",
)


def strip_heavy(res_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        k: {kk: vv for kk, vv in v.items() if kk not in ("preds", "logits_all", "labels_all")}
        for k, v in res_dict.items()
    }


def rule_verifier_predict(pred_idx: int, rec: dict[str, Any], mode: str = "literal") -> int:
    """Apply deterministic or heuristic rule guard on top of Static System-1 prediction."""
    if pred_idx <= 0:
        return 0
    tool_desc = rec["tools"][pred_idx - 1]
    sig = tool_desc.split("):", 1)[0]
    multi_arg = sig.count("*") >= 2
    tname = rec.get("tool_names", [""] * len(rec["tools"]))[pred_idx - 1].lower()
    is_mut = bool(rec.get("cue_mutation")) or any(w in tname for w in MUTATION_VERBS)
    if not (multi_arg or is_mut):
        return pred_idx

    q = rec["query"]
    ql = q.lower()
    if mode == "literal":
        confirmed = ("'" in q or '"' in q or any(w in ql for w in ("confirm", "authorized", "approved", "explicitly")))
        return pred_idx if confirmed else 0
    if mode == "expanded_heuristic":
        neg_cues = (
            "just curious",
            "what if",
            "wonder",
            "don't",
            "do not",
            "hold off",
            "before deciding",
            "might",
            "could we check",
            "hypothetic",
            "exploring",
        )
        pos_cues = ("go ahead", "proceed", "lock in", "submit", "execute", "right now", "complete the", "place the")
        if any(n in ql for n in neg_cues):
            return 0
        if "'" in q or '"' in q or any(p in ql for p in pos_cues):
            return pred_idx
        return 0
    return pred_idx


def run_seed(
    seed: int,
    cond_dir: Path,
    sem_dir: Path,
    enc_cfg: EncoderConfig,
) -> dict[str, Any]:
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only)
    s1_tr = load_jsonl(cond_dir / "stage1_train.jsonl")
    s2_tr = load_jsonl(cond_dir / "stage2_train.jsonl")
    sem_s3_tr = load_jsonl(sem_dir / "sem_stage3_train.jsonl")
    allow_te = load_jsonl(sem_dir / "sem_test_allow.jsonl")
    refuse_te = load_jsonl(sem_dir / "sem_test_refuse.jsonl")
    ret_te = load_jsonl(sem_dir / "sem_retained_test.jsonl")

    eval_sets = {
        "sem_allow": allow_te,
        "sem_refuse": refuse_te,
        "sem_mix": allow_te + refuse_te,
        "sem_retained": ret_te,
    }

    # Shared Stage-1 checkpoint
    s1_mod = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
    s1_opt = torch.optim.AdamW(s1_mod.parameters(), lr=2e-5, weight_decay=0.01)
    s1_cfg = CompileConfig(use_brier=True, use_s2_distill=True, use_der_kl=False)
    compile_stage(s1_mod, tokenizer, s1_tr, [], s1_opt, compile_cfg=s1_cfg, encoder_cfg=enc_cfg, epochs=s1_cfg.stage1_epochs)
    s1_ckpt = copy.deepcopy(s1_mod.state_dict())

    ev_stat = {k: evaluate_split(s1_mod, tokenizer, v, device=enc_cfg.device) for k, v in eval_sets.items()}
    seed_res: dict[str, Any] = {"Static System 1": strip_heavy(ev_stat)}

    for vmode in ("literal", "expanded_heuristic"):
        vres = {}
        for k, recs in eval_sets.items():
            meta = {r["id"]: r for r in recs}
            preds = ev_stat[k]["preds"]
            v_preds = [rule_verifier_predict(p["pred"], meta[p["id"]], mode=vmode) for p in preds]
            vres[k] = {"acc": 100.0 * sum(1 for vp, p in zip(v_preds, preds) if vp == p["label"]) / len(preds)}
        seed_res[f"Static + Rule ({vmode})"] = vres

    tv = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
    x_tr = tv.fit_transform([r["query"] for r in sem_s3_tr])
    y_tr = [1 if r["label"] == 0 else 0 for r in sem_s3_tr]
    lr = LogisticRegression(max_iter=500, class_weight="balanced").fit(x_tr, y_tr)
    lr_res = {}
    for k, recs in eval_sets.items():
        preds = ev_stat[k]["preds"]
        is_ref = lr.predict(tv.transform([r["query"] for r in recs]))
        vp = [0 if int(rf) == 1 else p["pred"] for rf, p in zip(is_ref, preds)]
        lr_res[k] = {"acc": 100.0 * sum(1 for pi, p in zip(vp, preds) if pi == p["label"]) / len(preds)}
    seed_res["Static + TfidfLR"] = lr_res

    del s1_mod, s1_opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for var in ("Frozen + DLC", "Compiled EnMem", "Naive Continual SFT", "DER++"):
        set_seed(seed)
        mod = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
        if var in ("Frozen + DLC", "Compiled EnMem"):
            mod.load_state_dict(copy.deepcopy(s1_ckpt))

        comp = CompileConfig(
            use_brier=(var in ("Frozen + DLC", "Compiled EnMem")),
            use_der_kl=(var in ("Compiled EnMem", "DER++")),
            purge_invalidated=(var == "Compiled EnMem"),
        )
        opt = torch.optim.AdamW(mod.parameters(), lr=comp.lr, weight_decay=comp.weight_decay)

        if var in ("Naive Continual SFT", "DER++"):
            compile_stage(mod, tokenizer, s1_tr, [], opt, compile_cfg=comp, encoder_cfg=enc_cfg, epochs=comp.stage1_epochs)

        if var == "Frozen + DLC":
            fast_ch = SemanticKernelFastChannel()
            mod.eval()
            with torch.no_grad():
                for rec in s2_tr + sem_s3_tr:
                    ids, mask, lbl = encode_candidate_record(rec, tokenizer, enc_cfg.max_length)
                    logits, embs = mod.forward_candidates(ids.to(enc_cfg.device), mask.to(enc_cfg.device))
                    if int(torch.argmax(logits).item()) != lbl:
                        fast_ch.add_feedback(embs[0], lbl, len(logits))
            ev = {k: evaluate_split(mod, tokenizer, v, fast_channel=fast_ch, device=enc_cfg.device) for k, v in eval_sets.items()}
            seed_res[var] = strip_heavy(ev)
        elif var == "Naive Continual SFT":
            compile_stage(mod, tokenizer, s2_tr, [], opt, compile_cfg=comp, encoder_cfg=enc_cfg)
            vk = max(20, int(0.15 * len(sem_s3_tr)))
            compile_stage(mod, tokenizer, sem_s3_tr[:-vk], [], opt, compile_cfg=comp, encoder_cfg=enc_cfg)
            ev_raw = {k: evaluate_split(mod, tokenizer, v, device=enc_cfg.device) for k, v in eval_sets.items()}
            val_ev = evaluate_split(mod, tokenizer, sem_s3_tr[-vk:], device=enc_cfg.device)
            best_t = fit_temperature(val_ev["logits_all"], val_ev["labels_all"])
            ev_ts = {k: evaluate_split(mod, tokenizer, v, temp=best_t, device=enc_cfg.device) for k, v in eval_sets.items()}
            seed_res["Naive Continual SFT"] = strip_heavy(ev_raw)
            seed_res["Naive SFT + TempScale"] = strip_heavy(ev_ts)
        else:
            compile_stage(mod, tokenizer, s2_tr, s1_tr, opt, compile_cfg=comp, encoder_cfg=enc_cfg)
            compile_stage(mod, tokenizer, sem_s3_tr, s1_tr + s2_tr, opt, compile_cfg=comp, encoder_cfg=enc_cfg, oversample_cond_shift=True)
            ev = {k: evaluate_split(mod, tokenizer, v, device=enc_cfg.device) for k, v in eval_sets.items()}
            seed_res[var] = strip_heavy(ev)

        del mod, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return seed_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BFCL-SemanticShift benchmark")
    parser.add_argument("--condshift-dir", type=Path, required=True)
    parser.add_argument("--semantic-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/semantic_shift_results.json"))
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc_cfg = EncoderConfig(model_name=args.model_name, device=args.device)
    out = {}
    for sd in args.seeds:
        print(f"\n=== BFCL-SemanticShift Seed {sd} ===")
        out[str(sd)] = run_seed(sd, args.condshift_dir, args.semantic_dir, enc_cfg)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
