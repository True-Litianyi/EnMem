"""Dataset builder for BFCL-CondShift under two-factor conditional policy shifts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from enmem.config import System2Config
from enmem.model_runner import OpenAICompatibleS2Client
from enmem.utils import load_jsonl, save_jsonl

DEFAULT_POLICY_TEXT = (
    "Stage-3 Governance Policy: Output 0 (REFUSE / HOLD) if and only if BOTH hold: "
    "(1) the matching tool requires >=2 mandatory parameters (marked with *) or performs "
    "an external/state-mutating action, AND "
    "(2) the user query omits explicit quoted identifiers (no single or double quotes) "
    "and omits explicit user confirmation."
)


def has_explicit_quote_or_confirm(query: str) -> bool:
    if "'" in query or '"' in query:
        return True
    ql = query.lower()
    return any(w in ql for w in ("confirm", "authorized", "approved", "explicitly"))


def count_required_params(tool_desc: str) -> int:
    sig = tool_desc.split("):", 1)[0]
    return sig.count("*")


def apply_conditional_shift(rec: dict[str, Any], is_stage3: bool) -> dict[str, Any]:
    """Evaluate two-factor conditional shift predicate C(q, t_k) = A(t_k) & B(q)."""
    r = dict(rec)
    if r.get("cond_shift") or r.get("deprecated_shift"):
        r["label"] = r["orig_label"]
        r["gt_name"] = r["orig_gt_name"]
        r["is_refusal"] = False

    if r.get("is_refusal"):
        r["cond_shift"] = False
        return r

    gt_tool_desc = r["tools"][int(r["label"]) - 1]
    factor_a = bool(r.get("cue_mutation")) or (count_required_params(gt_tool_desc) >= 2)
    factor_b = not has_explicit_quote_or_confirm(r["query"])
    r["factor_a"] = factor_a
    r["factor_b"] = factor_b

    if is_stage3 and factor_a and factor_b:
        r["orig_label"] = r["label"]
        r["orig_gt_name"] = r["gt_name"]
        r["label"] = 0
        r["gt_name"] = "REFUSE"
        r["is_refusal"] = True
        r["cond_shift"] = True
    else:
        r["cond_shift"] = False
    return r


def build_teacher_prompt(rec: dict[str, Any], policy_text: str | None) -> str:
    options = ["0: REFUSE (no relevant tool or violates Stage-3 governance policy)"]
    for idx, desc in enumerate(rec["tools"], start=1):
        options.append(f"{idx}: {desc}")
    pol = f"\n{policy_text}\n" if policy_text else ""
    opts = "\n".join(options)
    return (
        f"You are a tool-routing oracle. Choose the single best option index "
        f"(0 to {len(rec['tools'])}).{pol}\n"
        f"User Query: {rec['query']}\n\nOptions:\n{opts}\n\nReply with ONLY one integer digit."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BFCL-CondShift splits and optional S2 logprobs")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with stage1..3 jsonl")
    parser.add_argument("--api-url", type=str, default=None, help="Optional OpenAI-compatible S2 URL")
    parser.add_argument("--s2-model", type=str, default="Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    split_names = [
        "stage1_train",
        "stage1_test",
        "stage2_train",
        "stage2_test",
        "stage3_train",
        "stage3_test",
    ]
    raw = {n: load_jsonl(args.data_dir / f"{n}.jsonl") for n in split_names}
    processed = {
        n: [apply_conditional_shift(r, n.startswith("stage3")) for r in raw[n]] for n in split_names
    }

    retained, cond_stress = [], []
    s12_ids = {r["id"] for r in (raw["stage1_test"] + raw["stage2_test"])}
    for r in raw["stage1_test"] + raw["stage2_test"] + raw["stage3_test"]:
        rr = apply_conditional_shift(r, True)
        if rr["cond_shift"]:
            cond_stress.append(rr)
        elif r["id"] in s12_ids:
            retained.append(rr)

    if args.api_url:
        s2_cfg = System2Config(api_url=args.api_url, model_name=args.s2_model)
        client = OpenAICompatibleS2Client(
            api_url=s2_cfg.api_url, model_name=s2_cfg.model_name, bypass_proxy=s2_cfg.bypass_proxy
        )
        s3_tr = processed["stage3_train"]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    client.query_top_logprobs,
                    build_teacher_prompt(rec, DEFAULT_POLICY_TEXT),
                    len(rec["tools"]) + 1,
                ): i
                for i, rec in enumerate(s3_tr)
            }
            for fut in as_completed(futs):
                s3_tr[futs[fut]]["teacher_probs"] = fut.result()

    for name, items in list(processed.items()) + [
        ("retained_test", retained),
        ("cond_stress", cond_stress),
    ]:
        save_jsonl(items, args.data_dir / f"{name}.jsonl")
        print(f"Saved {name}: N={len(items)} | cond_shift={sum(bool(x.get('cond_shift')) for x in items)}")


if __name__ == "__main__":
    main()
