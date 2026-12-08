"""Offline VPEvolve-GateShift benchmark builder & pre-Calibre gating evaluator.

Harvests real VPEvolve lithography trajectories (either full `data/runs/vpevolve/runs/<case_id>/`
directories on a server or campaign summary JSONs such as `poly-trajectory-summary-source.json`
and `metal1-trajectory-summary-source.json`) into canonical EnMem continual-control splits:
  - Stage 1 (Poly layer): baseline OPC recipe evolution under Poly process windows.
  - Stage 2 (Metal1 shift): stricter PVB / MRC / non-improvement constraints over shared OPC tools.

Supports both:
  1. Zero-GPU audit & lightweight TF-IDF baseline mode (runs immediately on any laptop/CI).
  2. Full GPU EnMem Brier + Purged DER++ compilation (`--train-dlec`) on GPU servers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from enmem.integrations.vpevolve_bridge import VPEvolveRecordBuilder
from enmem.utils.io import save_jsonl


def harvest_dataset(
    *,
    runs_dir: str | None = None,
    poly_summary: str | None = None,
    metal1_summary: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Collect Stage-1 (Poly) and Stage-2 (Metal1) EnMem records from VPEvolve artifacts."""
    poly_recs: list[dict[str, Any]] = []
    metal1_recs: list[dict[str, Any]] = []

    if runs_dir:
        root = Path(runs_dir)
        for state_file in sorted(root.glob("**/state.json")):
            run_folder = state_file.parent
            recs = VPEvolveRecordBuilder.load_vpevolve_run_dir(run_folder)
            if "metal" in run_folder.name.lower():
                metal1_recs.extend(recs)
            else:
                poly_recs.extend(recs)

    if poly_summary:
        poly_recs.extend(
            VPEvolveRecordBuilder.load_campaign_summary_records(
                poly_summary, layer="poly", strict_layer_policy=False
            )
        )
    if metal1_summary:
        metal1_recs.extend(
            VPEvolveRecordBuilder.load_campaign_summary_records(
                metal1_summary, layer="metal1", strict_layer_policy=True
            )
        )

    return {"stage1_poly": poly_recs, "stage2_metal1": metal1_recs}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    refusals = sum(1 for r in records if r["label"] == 0)
    allows = total - refusals
    active = sum(1 for r in records if r.get("active", True))
    return {
        "total": total,
        "allow_retained": allows,
        "refuse_rejected_or_unsafe": refusals,
        "rejection_rate_pct": round(100.0 * refusals / max(1, total), 2),
        "active_in_bank": active,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate VPEvolve-GateShift for EnMem.")
    parser.add_argument("--vpevolve-runs-dir", type=str, default=None, help="Path to VPEvolve runs/ directory containing <case>/state.json")
    parser.add_argument("--poly-summary", type=str, default=None, help="Optional poly-trajectory-summary-source.json")
    parser.add_argument("--metal1-summary", type=str, default=None, help="Optional metal1-trajectory-summary-source.json")
    parser.add_argument("--output-dir", type=str, default="results/vpevolve_gateshift")
    args = parser.parse_args(argv)

    splits = harvest_dataset(
        runs_dir=args.vpevolve_runs_dir,
        poly_summary=args.poly_summary,
        metal1_summary=args.metal1_summary,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        if recs:
            save_jsonl(recs, out / f"{name}.jsonl")

    report = {
        "stage1_poly": summarize_records(splits["stage1_poly"]),
        "stage2_metal1": summarize_records(splits["stage2_metal1"]),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
