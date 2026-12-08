"""Build zero-leakage 16-train / 4-unseen-eval seed dataset from VPEvolve_Paper/paper_data.

STRICT SPLIT:
- 4 PERMANENTLY LOCKED UNSEEN LAYOUTS (very_dense OOD density shift):
  * metal_09 -> metal1-47-very_dense-x80-y220
  * metal_10 -> metal1-50-very_dense-x640-y360
  * poly_09  -> poly-21-very_dense-x640-y20
  * poly_10  -> poly-22-very_dense-x800-y80
- 16 TRAINING LAYOUTS (very_sparse / sparse / medium / dense):
  * metal_01..metal_08 + poly_01..poly_08
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import argparse

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import DEFAULT_DATA_DIR  # noqa: E402
from enmem.litho_vpe.serializer import (  # noqa: E402
    DEFAULT_R0_KNOBS,
    compute_composite_reward,
    serialize_transition,
    update_knobs_from_diff,
)

UNSEEN_CASE_IDS = {
    "metal1-47-very_dense-x80-y220",
    "metal1-50-very_dense-x640-y360",
    "poly-21-very_dense-x640-y20",
    "poly-22-very_dense-x800-y80",
    "metal_09",
    "metal_10",
    "poly_09",
    "poly_10",
}


def summarize_hotspots_from_evidence(ev: dict) -> str:
    sp = ev.get("spatial") or {}
    ffr = sp.get("fixed_focus_responses") or []
    parts = []
    for i, r in enumerate(ffr[:4], start=1):
        b = r.get("before_signed_epe_nm")
        if b is not None:
            parts.append("hs%d:%+.1fnm" % (i, float(b)))
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage seed_train_16 / eval_unseen_4 JSONL splits.")
    ap.add_argument("--paper-data-dir", required=True, help="Directory holding raw VPEvolve trial JSON traces")
    ap.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR), help="Output dataset directory")
    args = ap.parse_args()

    paper_root = Path(args.paper_data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group evidence files by trajectory directory so we can chain-reconstruct parent knobs!
    traj_dirs: dict[Path, list[Path]] = defaultdict(list)
    for p in paper_root.rglob("evidence/trial-*.json"):
        traj_dirs[p.parent].append(p)

    # Deduplicate by (case_id, parent_sha, child_sha)
    seen_keys = set()
    train_rows = []
    unseen_rows = []
    stats = Counter()

    for ev_dir, files in sorted(traj_dirs.items()):
        # Sort trials numerically: trial-1, trial-2, ...
        def _tnum(p: Path) -> int:
            try:
                return int(p.stem.split("-")[-1])
            except Exception:
                return 999999

        files.sort(key=_tnum)
        knobs_by_sha: dict[str, dict[str, str]] = {}

        for p in files:
            try:
                e = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                stats["parse_err"] += 1
                continue
            ctx = e.get("context") or {}
            case = ctx.get("case") or {}
            cid = str(case.get("case_id") or "unknown")
            fam = str(case.get("pattern_family") or "unknown")
            domain = "poly" if cid.startswith("poly") else "metal"

            pr_sha = str((e.get("parent_recipe") or {}).get("sha256") or "")
            cr_sha = str((e.get("child_recipe") or {}).get("sha256") or "")
            raw_diff = str(e.get("actual_diff") or (e.get("executed_changes") or {}).get("global_diff") or "")

            parent_knobs = knobs_by_sha.get(pr_sha, dict(DEFAULT_R0_KNOBS))
            child_knobs = update_knobs_from_diff(parent_knobs, raw_diff)
            if cr_sha:
                knobs_by_sha[cr_sha] = child_knobs

            if not pr_sha or not cr_sha:
                stats["missing_sha"] += 1
                continue
            key = (cid, pr_sha, cr_sha)
            if key in seen_keys:
                stats["dedup_skipped"] += 1
                continue
            seen_keys.add(key)

            before_m = e.get("before") or {}
            after_m = e.get("after") or {}
            if before_m.get("edge_normal_max_epe_nm") is None:
                stats["missing_before"] += 1
                continue

            meas_valid = bool(e.get("measurement_valid", False)) and e.get("status") != "evaluation_failed"
            feas = bool(((e.get("decision") or {}).get("assessment") or {}).get("feasible", False))
            reward, d_max, qfail = compute_composite_reward(before_m, after_m, feas, meas_valid)
            strong_imp = 1 if (qfail == 0 and d_max >= 0.5) else 0
            b_pvb = float(before_m.get("pv_band_area_per_target_edge_um") or 0.0)
            a_pvb = float((after_m or {}).get("pv_band_area_per_target_edge_um") or b_pvb)
            d_pvb_nm = round((b_pvb - a_pvb) * 1000.0, 4)

            hs_sum = summarize_hotspots_from_evidence(e)
            text = serialize_transition(
                domain=domain,
                pattern_family=fam,
                stage="full_window",
                before_metrics=before_m,
                parent_knobs=parent_knobs,
                raw_diff=raw_diff,
                hotspots_summary=hs_sum,
                local_rules_count=0,
            )

            rec = {
                "source": "seed_paper_data",
                "round_tag": "V0",
                "case_id": cid,
                "domain": domain,
                "pattern_family": fam,
                "stage": "full_window",
                "group_id": "%s|%s" % (cid, pr_sha[:16]),
                "parent_sha": pr_sha[:16],
                "child_sha": cr_sha[:16],
                "before_max_epe_nm": round(float(before_m["edge_normal_max_epe_nm"]), 4),
                "after_max_epe_nm": round(float(after_m["edge_normal_max_epe_nm"]), 4)
                if after_m.get("edge_normal_max_epe_nm") is not None
                else None,
                "delta_max_epe_nm": round(d_max, 4),
                "delta_pvb_nm": d_pvb_nm,
                "quality_failed": qfail,
                "strong_improve": strong_imp,
                "reward": reward,
                "text": text,
            }
            if cid in UNSEEN_CASE_IDS:
                unseen_rows.append(rec)
            else:
                train_rows.append(rec)

    # Check within-group statistics (groups with >= 2 candidates enable GRPO / ranking!)
    def _group_stats(rows: list[dict]) -> dict:
        g = defaultdict(list)
        for r in rows:
            g[r["group_id"]].append(r)
        multi = [v for v in g.values() if len(v) >= 2]
        nontriv = [v for v in multi if (max(x["reward"] for x in v) - min(x["reward"] for x in v)) > 0.25]
        return {
            "rows": len(rows),
            "unique_cases": len(set(r["case_id"] for r in rows)),
            "qfail_rate": round(sum(r["quality_failed"] for r in rows) / max(1, len(rows)), 4),
            "strong_imp_rate": round(sum(r["strong_improve"] for r in rows) / max(1, len(rows)), 4),
            "total_groups": len(g),
            "groups_ge_2": len(multi),
            "nontrivial_ranking_groups": len(nontriv),
        }

    # Verify ZERO case_id overlap
    train_cases = set(r["case_id"] for r in train_rows)
    unseen_cases = set(r["case_id"] for r in unseen_rows)
    assert not (train_cases & unseen_cases), "LEAKAGE DETECTED!"

    train_path = out_dir / "seed_train_16.jsonl"
    eval_path = out_dir / "eval_unseen_4.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in unseen_rows) + "\n", encoding="utf-8")

    summary = {
        "train_16": _group_stats(train_rows),
        "eval_unseen_4": _group_stats(unseen_rows),
        "train_cases": sorted(train_cases),
        "unseen_cases": sorted(unseen_cases),
        "skipped_stats": dict(stats),
    }
    (out_dir / "seed_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nSAMPLE SERIALIZED TEXT:\n" + train_rows[0]["text"])


if __name__ == "__main__":
    main()
