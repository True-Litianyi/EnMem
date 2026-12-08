"""4-Stage Bidirectional Policy Shift & Reactivation benchmark (Stage 3 Restrict -> Stage 4 Re-Allow)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from enmem.config import CompileConfig, EncoderConfig
from enmem.model_runner import System1Encoder, encode_candidate_record
from enmem.routing import SemanticKernelFastChannel
from enmem.stages import compile_stage, evaluate_split
from enmem.utils import load_jsonl, set_seed


def flip_to_stage4_reactivated(rec: dict[str, Any]) -> dict[str, Any]:
    """Apply Stage-4 policy: re-allow non-mutating multi-arg tools previously shifted at Stage 3."""
    r = dict(rec)
    if r.get("cond_shift") and not r.get("cue_mutation"):
        r["label"] = int(r["orig_label"])
        r["gt_name"] = r["orig_gt_name"]
        r["is_refusal"] = False
        r["cond_shift"] = False
        r["stage4_reactivated"] = True
    return r


def strip_heavy(res_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        k: {kk: vv for kk, vv in v.items() if kk not in ("preds", "logits_all", "labels_all")}
        for k, v in res_dict.items()
    }


def build_stage4_splits(
    s3_tr: list[dict[str, Any]],
    ret_te: list[dict[str, Any]],
    s3_te: list[dict[str, Any]],
    cond_st: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    s4_tr, react_tr, stay_rest_tr = [], [], []
    for r in s3_tr:
        if r.get("cond_shift") and not r.get("cue_mutation"):
            rr = flip_to_stage4_reactivated(r)
            s4_tr.append(rr)
            react_tr.append(rr)
        else:
            s4_tr.append(dict(r))
            if r.get("cond_shift") and r.get("cue_mutation"):
                stay_rest_tr.append(dict(r))

    s4_batch = s4_tr + react_tr + stay_rest_tr + stay_rest_tr
    eval4 = {
        "retained_test": ret_te,
        "s4_reactivated": [flip_to_stage4_reactivated(r) for r in cond_st if not r.get("cue_mutation")],
        "s4_still_restricted": [dict(r) for r in cond_st if r.get("cue_mutation")],
        "s3_test_s4": [flip_to_stage4_reactivated(r) for r in s3_te],
    }
    return s4_batch, eval4


def sample_stage4_anchors(
    active_s12: list[dict[str, Any]],
    active_s3: list[dict[str, Any]],
    anchor_budget: int = 250,
    sampling: str = "uniform",
) -> list[dict[str, Any]]:
    """Sample Stage-4 replay anchors using uniform or stratified active-boundary sampling."""
    pool = active_s12 + active_s3
    if len(pool) <= anchor_budget:
        return list(pool)
    if sampling == "stratified":
        minority = [r for r in active_s3 if r.get("cond_shift") and r.get("cue_mutation")]
        majority = [r for r in pool if not (r.get("cond_shift") and r.get("cue_mutation"))]
        min_quota = min(len(minority), max(1, int(0.40 * anchor_budget)))
        picked_min = random.sample(minority, min_quota) if minority else []
        rem = anchor_budget - len(picked_min)
        picked_maj = random.sample(majority, min(rem, len(majority))) if majority else []
        return picked_min + picked_maj
    return random.sample(pool, anchor_budget)


def run_seed(
    seed: int,
    data_dir: Path,
    enc_cfg: EncoderConfig,
    sampling: str = "uniform",
) -> dict[str, Any]:
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only)
    s1_tr = load_jsonl(data_dir / "stage1_train.jsonl")
    s2_tr = load_jsonl(data_dir / "stage2_train.jsonl")
    s3_tr = load_jsonl(data_dir / "stage3_train.jsonl")
    ret_te = load_jsonl(data_dir / "retained_test.jsonl")
    s3_te = load_jsonl(data_dir / "stage3_test.jsonl")
    cond_st = load_jsonl(data_dir / "cond_stress.jsonl")

    s4_batch, eval4 = build_stage4_splits(s3_tr, ret_te, s3_te, cond_st)

    base = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
    base_opt = torch.optim.AdamW(base.parameters(), lr=2e-5, weight_decay=0.01)
    s1_cfg = CompileConfig(use_brier=True, use_s2_distill=True, use_der_kl=False)
    compile_stage(base, tokenizer, s1_tr, [], base_opt, compile_cfg=s1_cfg, encoder_cfg=enc_cfg, epochs=s1_cfg.stage1_epochs)
    s1_ckpt = copy.deepcopy(base.state_dict())
    del base, base_opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out: dict[str, Any] = {}
    for var in ("Compiled EnMem", "DER++", "Naive Continual SFT", "Frozen + DLC"):
        set_seed(seed)
        mod = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
        if var in ("Compiled EnMem", "Frozen + DLC"):
            mod.load_state_dict(copy.deepcopy(s1_ckpt))

        comp = CompileConfig(
            use_brier=(var in ("Compiled EnMem", "Frozen + DLC")),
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
                for rec in s2_tr + s3_tr + s4_batch:
                    ids, mask, lbl = encode_candidate_record(rec, tokenizer, enc_cfg.max_length)
                    logits, embs = mod.forward_candidates(ids.to(enc_cfg.device), mask.to(enc_cfg.device))
                    if int(torch.argmax(logits).item()) != lbl:
                        fast_ch.add_feedback(embs[0], lbl, len(logits))
            ev = {k: evaluate_split(mod, tokenizer, v, fast_channel=fast_ch, device=enc_cfg.device) for k, v in eval4.items()}
            out[var] = strip_heavy(ev)
        else:
            # Stage 2
            compile_stage(mod, tokenizer, s2_tr, s1_tr if comp.use_der_kl else [], opt, compile_cfg=comp, encoder_cfg=enc_cfg)
            # Stage 3 (Restrict Factor A & B)
            compile_stage(
                mod,
                tokenizer,
                s3_tr,
                (s1_tr + s2_tr) if comp.use_der_kl else [],
                opt,
                compile_cfg=comp,
                encoder_cfg=enc_cfg,
                oversample_cond_shift=True,
            )
            # Stage 4 (Bidirectional Re-Allow `not cue_mutation` via Explicit Bank metadata update)
            if var == "Compiled EnMem":
                active_s12 = [r for r in (s1_tr + s2_tr) if not (not r["is_refusal"] and r.get("cue_mutation") and r.get("factor_b"))]
                active_s3 = [r for r in s3_tr if not (r.get("cond_shift") and not r.get("cue_mutation"))]
                pool4 = sample_stage4_anchors(
                    active_s12, active_s3, anchor_budget=comp.anchor_budget, sampling=sampling
                )
            elif var == "DER++":
                pool4 = s1_tr + s2_tr + s3_tr
            else:
                pool4 = []
            # Skip redundant purge inside compile_stage since pool4 already encodes Stage-4 active flags
            c4 = copy.deepcopy(comp)
            c4.purge_invalidated = False
            if var == "Compiled EnMem":
                c4.anchor_budget = len(pool4)
            compile_stage(mod, tokenizer, s4_batch, pool4, opt, compile_cfg=c4, encoder_cfg=enc_cfg)
            ev = {k: evaluate_split(mod, tokenizer, v, device=enc_cfg.device) for k, v in eval4.items()}
            out[var] = strip_heavy(ev)

        del mod, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-Stage Bidirectional Reversal benchmark")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/stage4_reversal_3seed.json"))
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--sampling", choices=("uniform", "stratified"), default="stratified")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc_cfg = EncoderConfig(model_name=args.model_name, device=args.device)
    all_res = {}
    for sd in args.seeds:
        print(f"\n=== 4-Stage Bidirectional Reversal ({args.sampling}) Seed {sd} ===")
        all_res[str(sd)] = run_seed(sd, args.data_dir, enc_cfg, sampling=args.sampling)
        with open(args.out, "w") as f:
            json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
