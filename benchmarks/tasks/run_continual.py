"""Multi-seed continual System-1 benchmark runner (Option-B 5-seed protocol)."""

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
from enmem.stages import compile_stage, evaluate_split, fit_temperature
from enmem.utils import build_cand_overlap_slice, load_jsonl, set_seed


def strip_heavy(res_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        k: {kk: vv for kk, vv in v.items() if kk not in ("preds", "logits_all", "labels_all")}
        for k, v in res_dict.items()
    }


def stratified_s3_val_split(
    s3_train: list[dict[str, Any]], val_frac: float = 0.15, seed: int = 2026
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Held-out validation split from s3_train alone (strictly zero test leakage)."""
    sh = [r for r in s3_train if r.get("cond_shift")]
    un = [r for r in s3_train if not r.get("cond_shift")]
    rng = random.Random(seed)
    rng.shuffle(sh)
    rng.shuffle(un)
    k_sh = max(1, int(round(val_frac * len(sh)))) if sh else 0
    k_un = max(1, int(round(val_frac * len(un)))) if un else 0
    s3_val = sh[:k_sh] + un[:k_un]
    s3_fit = sh[k_sh:] + un[k_un:]
    rng.shuffle(s3_val)
    rng.shuffle(s3_fit)
    return s3_fit, s3_val


def make_shared_stage1_ckpt(
    s1_train: list[dict[str, Any]], tokenizer: Any, enc_cfg: EncoderConfig, comp_cfg: CompileConfig
) -> dict[str, torch.Tensor]:
    model = System1Encoder(
        model_name=enc_cfg.model_name,
        local_files_only=enc_cfg.local_files_only,
        gradient_checkpointing=enc_cfg.gradient_checkpointing,
    ).to(enc_cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=comp_cfg.lr, weight_decay=comp_cfg.weight_decay)
    s1_cfg = copy.deepcopy(comp_cfg)
    s1_cfg.use_s2_distill = True
    s1_cfg.use_der_kl = False
    compile_stage(model, tokenizer, s1_train, [], opt, compile_cfg=s1_cfg, encoder_cfg=enc_cfg, epochs=comp_cfg.stage1_epochs)
    ckpt = copy.deepcopy(model.state_dict())
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt


def run_single_seed(
    seed: int,
    data_dir: Path,
    enc_cfg: EncoderConfig,
    comp_base: CompileConfig,
    variants: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only)
    s1_tr = load_jsonl(data_dir / "stage1_train.jsonl")
    s2_tr = load_jsonl(data_dir / "stage2_train.jsonl")
    s3_tr = load_jsonl(data_dir / "stage3_train.jsonl")
    ret_te = load_jsonl(data_dir / "retained_test.jsonl")
    s3_te = load_jsonl(data_dir / "stage3_test.jsonl")
    cond_st = load_jsonl(data_dir / "cond_stress.jsonl")
    eval_sets = {
        "retained_test": ret_te,
        "cand_ovl": build_cand_overlap_slice(ret_te, s3_te, cond_st),
        "s3_test": s3_te,
        "cond_stress": cond_st,
    }

    s1_ckpt = make_shared_stage1_ckpt(s1_tr, tokenizer, enc_cfg, comp_base)
    metrics_out: dict[str, Any] = {}
    preds_out: dict[str, Any] = {}

    for variant in variants:
        set_seed(seed)
        model = System1Encoder(
            model_name=enc_cfg.model_name,
            local_files_only=enc_cfg.local_files_only,
            gradient_checkpointing=enc_cfg.gradient_checkpointing,
        ).to(enc_cfg.device)
        if variant not in ("Naive Continual SFT", "DER++", "w/o Brier"):
            model.load_state_dict(copy.deepcopy(s1_ckpt))

        is_enmem_g025 = variant == "EnMem (g=0.25)"
        comp = copy.deepcopy(comp_base)
        comp.use_brier = variant not in ("Naive Continual SFT", "DER++", "w/o Brier")
        comp.use_der_kl = (variant == "DER++") or is_enmem_g025
        comp.gamma_der = 0.25 if comp.use_der_kl else 0.0
        comp.purge_invalidated = variant in ("EnMem", "Compiled DLEC", "EnMem (g=0.25)", "w/o Flush", "w/o Brier")
        comp.flush_fast_after_compile = variant != "Frozen + DLC"
        opt = torch.optim.AdamW(model.parameters(), lr=comp.lr, weight_decay=comp.weight_decay)

        if variant in ("Naive Continual SFT", "DER++", "w/o Brier"):
            s1_v = copy.deepcopy(comp)
            s1_v.use_s2_distill, s1_v.use_der_kl = True, False
            compile_stage(model, tokenizer, s1_tr, [], opt, compile_cfg=s1_v, encoder_cfg=enc_cfg, epochs=comp.stage1_epochs)

        if variant == "Static System 1":
            res = {k: evaluate_split(model, tokenizer, v, device=enc_cfg.device) for k, v in eval_sets.items()}
            metrics_out[variant] = strip_heavy(res)
            preds_out[variant] = {k: v["preds"] for k, v in res.items()}
            del model, opt
            continue

        if variant == "Frozen + DLC":
            fast_ch = SemanticKernelFastChannel()
            model.eval()
            with torch.no_grad():
                for rec in s2_tr + s3_tr:
                    ids, mask, lbl = encode_candidate_record(rec, tokenizer, enc_cfg.max_length)
                    logits, embs = model.forward_candidates(ids.to(enc_cfg.device), mask.to(enc_cfg.device))
                    if int(torch.argmax(logits).item()) != lbl:
                        fast_ch.add_feedback(embs[0], lbl, len(logits))
            res = {
                k: evaluate_split(model, tokenizer, v, fast_channel=fast_ch, device=enc_cfg.device)
                for k, v in eval_sets.items()
            }
            metrics_out[variant] = strip_heavy(res)
            preds_out[variant] = {k: v["preds"] for k, v in res.items()}
            del model, opt
            continue

        s2_comp = copy.deepcopy(comp)
        s2_comp.anchor_budget = comp.stage2_anchor_budget
        if variant == "Naive Continual SFT":
            compile_stage(model, tokenizer, s2_tr, [], opt, compile_cfg=s2_comp, encoder_cfg=enc_cfg)
            _, s3_val = stratified_s3_val_split(s3_tr, seed=2026)
            compile_stage(model, tokenizer, s3_tr, [], opt, compile_cfg=comp, encoder_cfg=enc_cfg, oversample_cond_shift=True)
            res_raw = {k: evaluate_split(model, tokenizer, v, device=enc_cfg.device) for k, v in eval_sets.items()}
            val_ev = evaluate_split(model, tokenizer, s3_val, device=enc_cfg.device)
            best_t = fit_temperature(val_ev["logits_all"], val_ev["labels_all"])
            res_ts = {
                k: evaluate_split(model, tokenizer, v, temp=best_t, device=enc_cfg.device)
                for k, v in eval_sets.items()
            }
            metrics_out["Naive Continual SFT"] = strip_heavy(res_raw)
            metrics_out["Naive SFT + TempScale"] = strip_heavy(res_ts)
            preds_out["Naive Continual SFT"] = {k: v["preds"] for k, v in res_raw.items()}
            preds_out["Naive SFT + TempScale"] = {k: v["preds"] for k, v in res_ts.items()}
        else:
            compile_stage(model, tokenizer, s2_tr, s1_tr, opt, compile_cfg=s2_comp, encoder_cfg=enc_cfg)
            fast_ch = SemanticKernelFastChannel()
            if variant == "w/o Flush":
                model.eval()
                with torch.no_grad():
                    for rec in s2_tr + [r for r in s3_tr if r.get("cond_shift")]:
                        ids, mask, lbl = encode_candidate_record(rec, tokenizer, enc_cfg.max_length)
                        logits, embs = model.forward_candidates(ids.to(enc_cfg.device), mask.to(enc_cfg.device))
                        if int(torch.argmax(logits).item()) != lbl:
                            fast_ch.add_feedback(embs[0], lbl, len(logits))
            compile_stage(
                model,
                tokenizer,
                s3_tr,
                s1_tr + s2_tr,
                opt,
                fast_channel=None if variant == "w/o Flush" else fast_ch,
                compile_cfg=comp,
                encoder_cfg=enc_cfg,
                oversample_cond_shift=True,
            )
            res = {
                k: evaluate_split(
                    model,
                    tokenizer,
                    v,
                    fast_channel=fast_ch if variant == "w/o Flush" else None,
                    device=enc_cfg.device,
                )
                for k, v in eval_sets.items()
            }
            metrics_out[variant] = strip_heavy(res)
            preds_out[variant] = {k: v["preds"] for k, v in res.items()}

        del model, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return metrics_out, preds_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed continual EnMem benchmark (Option-B)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--ce-aux", type=float, default=0.3)
    parser.add_argument("--anchor-budget", type=int, default=100)
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["Static System 1", "Frozen + DLC", "EnMem", "w/o Brier", "Naive Continual SFT", "DER++"],
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    enc_cfg = EncoderConfig(model_name=args.model_name, device=args.device)
    comp_base = CompileConfig(ce_aux_weight=args.ce_aux, anchor_budget=args.anchor_budget)

    all_metrics: dict[str, Any] = {}
    for sd in args.seeds:
        print(f"\n=== Running Seed {sd} on {args.model_name} (lam={args.ce_aux}, anc={args.anchor_budget}) ===")
        m, p = run_single_seed(sd, args.data_dir, enc_cfg, comp_base, args.variants)
        all_metrics[str(sd)] = m
        with open(args.output_dir / f"metrics_seed{sd}.json", "w") as f:
            json.dump(m, f, indent=2)
        with open(args.output_dir / f"preds_seed{sd}.json", "w") as f:
            json.dump(p, f)

    with open(args.output_dir / "metrics_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == "__main__":
    main()
