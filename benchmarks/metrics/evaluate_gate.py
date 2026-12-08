"""Threshold-free Selective Gate evaluation CLI (AUROC, AURC, Cov@Risk<=5%, tau sweep)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from enmem.utils import compute_aurc_and_coverage, compute_selective_auroc


def evaluate_predictions(
    preds_by_model: dict[str, dict[str, list[dict[str, Any]]]],
    s2_correct_map: dict[str, dict[str, bool]] | None = None,
    taus: list[float] | None = None,
) -> dict[str, Any]:
    taus = taus or [0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    report: dict[str, Any] = {}
    for model_name, splits in preds_by_model.items():
        report[model_name] = {}
        eval_splits = dict(splits)
        if "retained_test" in splits and "s3_test" in splits:
            eval_splits["stream_all"] = splits["retained_test"] + splits["s3_test"]

        for split_name, recs in eval_splits.items():
            scores = [float(r["conf"]) for r in recs]
            correct = [1 if int(r["pred"]) == int(r["label"]) else 0 for r in recs]
            auroc = compute_selective_auroc(scores, correct)
            aurc_info = compute_aurc_and_coverage(scores, correct)
            entry: dict[str, Any] = {
                "auroc": auroc,
                "aurc_pct": aurc_info["aurc_pct"],
                "cov_at_5pct_risk": aurc_info["cov_at_risk_pct"],
                "acc_at_80pct_cov": aurc_info["acc_at_80_pct"],
            }
            if s2_correct_map and split_name in s2_correct_map:
                s2m = s2_correct_map[split_name]
                entry["tau_sweep"] = {}
                for tau in taus:
                    esc = sum(1 for r in recs if float(r["conf"]) < tau)
                    ok = sum(
                        (int(r["pred"]) == int(r["label"]))
                        if float(r["conf"]) >= tau
                        else int(s2m.get(r["id"], False))
                        for r in recs
                    )
                    entry["tau_sweep"][str(tau)] = {
                        "acc": 100.0 * ok / max(1, len(recs)),
                        "esc_pct": 100.0 * esc / max(1, len(recs)),
                    }
            report[model_name][split_name] = entry
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AUROC, AURC, and selective tau sweeps")
    parser.add_argument("--preds", type=Path, required=True, help="Per-sample S1 predictions JSON")
    parser.add_argument("--s2-s3", type=Path, default=None, help="Optional S2 Stage-3 predictions JSON")
    parser.add_argument("--s2-stress", type=Path, default=None, help="Optional S2 Cond-Stress JSON")
    parser.add_argument("--s2-key", type=str, default="Qwen-100B")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with open(args.preds) as f:
        preds = json.load(f)

    s2_map: dict[str, dict[str, bool]] = {}
    if args.s2_s3 and args.s2_s3.exists():
        with open(args.s2_s3) as f:
            d3 = json.load(f)
        src = d3.get("s2_policy_s3_test", d3).get("preds", [])
        s2_map["s3_test"] = {r["id"]: bool(r["correct"]) for r in src}
    if args.s2_stress and args.s2_stress.exists():
        with open(args.s2_stress) as f:
            ds = json.load(f)
        src = ds.get(args.s2_key, ds).get("preds", [])
        s2_map["cond_stress"] = {r["id"]: bool(r["correct"]) for r in src}

    res = evaluate_predictions(preds, s2_correct_map=s2_map or None)
    for model, splits in res.items():
        print(f"\n[{model}]")
        for sp, m in splits.items():
            print(
                f"  {sp:<14} AUROC={m['auroc']:5.2f} | AURC={m['aurc_pct']:5.2f}% | "
                f"Cov@Risk<=5%={m['cov_at_5pct_risk']:5.1f}% | Acc@80%={m['acc_at_80pct_cov']:5.2f}%"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
