"""Streaming Dual-Layer Sawtooth dynamics runner (online F -> compile -> purge flush)."""

from __future__ import annotations

import argparse
import copy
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
from enmem.utils import build_cand_overlap_slice, load_jsonl, set_seed


@torch.no_grad()
def ingest_stream_chunk(
    model: System1Encoder,
    tokenizer: Any,
    chunk: list[dict[str, Any]],
    fast_ch: SemanticKernelFastChannel,
    enc_cfg: EncoderConfig,
) -> None:
    model.eval()
    for rec in chunk:
        ids, mask, lbl = encode_candidate_record(rec, tokenizer, enc_cfg.max_length)
        ids, mask = ids.to(enc_cfg.device), mask.to(enc_cfg.device)
        with torch.cuda.amp.autocast(enabled=enc_cfg.use_bf16 and ids.is_cuda, dtype=torch.bfloat16):
            logits, embs = model.forward_candidates(ids, mask)
        logits_f = logits.float() + fast_ch.compute_delta(embs[0], len(logits))
        if int(torch.argmax(logits_f).item()) != lbl:
            fast_ch.add_feedback(embs[0], lbl, len(logits))


def strip_eval(model: System1Encoder, tokenizer: Any, splits: dict[str, list[dict[str, Any]]], fast_ch: SemanticKernelFastChannel | None, device: str) -> dict[str, Any]:
    out = {}
    for k, recs in splits.items():
        ev = evaluate_split(model, tokenizer, recs, fast_channel=fast_ch, device=device)
        out[k] = {kk: vv for kk, vv in ev.items() if kk not in ("preds", "logits_all", "labels_all")}
    out["fast_entries"] = len(fast_ch.entries) if fast_ch is not None else 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run streaming EnMem sawtooth closed-loop benchmark")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/streaming_sawtooth.json"))
    args = parser.parse_args()

    set_seed(args.seed)
    enc_cfg = EncoderConfig(model_name=args.model_name, device=args.device)
    comp_cfg = CompileConfig()
    tokenizer = AutoTokenizer.from_pretrained(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only)

    s1_tr = load_jsonl(args.data_dir / "stage1_train.jsonl")
    s2_tr = load_jsonl(args.data_dir / "stage2_train.jsonl")
    s3_tr = load_jsonl(args.data_dir / "stage3_train.jsonl")
    ret_te = load_jsonl(args.data_dir / "retained_test.jsonl")
    s3_te = load_jsonl(args.data_dir / "stage3_test.jsonl")
    cond_st = load_jsonl(args.data_dir / "cond_stress.jsonl")
    eval4 = {
        "retained_test": ret_te,
        "cand_ovl": build_cand_overlap_slice(ret_te, s3_te, cond_st),
        "s3_test": s3_te,
        "cond_stress": cond_st,
    }

    model = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=comp_cfg.lr, weight_decay=comp_cfg.weight_decay)

    s1_cfg = copy.deepcopy(comp_cfg)
    s1_cfg.use_s2_distill, s1_cfg.use_der_kl = True, False
    compile_stage(model, tokenizer, s1_tr, [], opt, compile_cfg=s1_cfg, encoder_cfg=enc_cfg, epochs=comp_cfg.stage1_epochs)
    compile_stage(model, tokenizer, s2_tr, s1_tr, opt, compile_cfg=comp_cfg, encoder_cfg=enc_cfg)
    s2_ckpt = copy.deepcopy(model.state_dict())

    stream = list(s3_tr)
    random.Random(args.seed).shuffle(stream)
    fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    cuts = [int(round(f * len(stream))) for f in fracs]

    fast_ch = SemanticKernelFastChannel()
    milestones = []
    prev = 0
    for frac, cut in zip(fracs, cuts):
        if cut > prev:
            ingest_stream_chunk(model, tokenizer, stream[prev:cut], fast_ch, enc_cfg)
        prev = cut
        milestones.append(
            {
                "step": f"{int(frac * 100)}%",
                "periodic_compile_only": strip_eval(model, tokenizer, eval4, None, enc_cfg.device),
                "fast_channel_active": strip_eval(model, tokenizer, eval4, fast_ch, enc_cfg.device),
            }
        )

    model_s3 = System1Encoder(enc_cfg.model_name, local_files_only=enc_cfg.local_files_only).to(enc_cfg.device)
    model_s3.load_state_dict(copy.deepcopy(s2_ckpt))
    opt_s3 = torch.optim.AdamW(model_s3.parameters(), lr=comp_cfg.lr, weight_decay=comp_cfg.weight_decay)
    compile_stage(
        model_s3, tokenizer, s3_tr, s1_tr + s2_tr, opt_s3, compile_cfg=comp_cfg, encoder_cfg=enc_cfg, oversample_cond_shift=True
    )
    post = {
        "unflushed_enmem": strip_eval(model_s3, tokenizer, eval4, fast_ch, enc_cfg.device),
        "closed_loop_enmem": strip_eval(model_s3, tokenizer, eval4, None, enc_cfg.device),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"milestones": milestones, "post_compile": post}, f, indent=2)
    print(f"Saved streaming sawtooth report to {args.out}")


if __name__ == "__main__":
    main()
