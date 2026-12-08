"""Prepare 32 verified ±2.0um optical-halo physical clip arenas across the 16 TRAINING layouts.

STRICT ZERO LEAKAGE:
- ONLY processes metal_01..metal_08 and poly_01..poly_08 (16 training cases).
- PERMANENTLY EXCLUDES metal_09, metal_10, poly_09, poly_10 (4 unseen very_dense test cases).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import (  # noqa: E402
    ensure_vpevolve,
    get_layouts_dir,
    load_cases_catalog,
    load_or_build_request,
    render_svrf_for_model,
)
from enmem.litho_vpe.rdb_clipper import clip_gds_with_halo  # noqa: E402

REPO = ensure_vpevolve()
from vpevolve.environment import measurement, physical  # noqa: E402

LOCKED_UNSEEN = {"metal_09", "metal_10", "poly_09", "poly_10"}
TRAIN_CASES = [f"metal_{i:02d}" for i in range(1, 9)] + [f"poly_{i:02d}" for i in range(1, 9)]


def build_base_contract(case_meta: dict, layout_path: Path, gauges_path: Path, recipe_path: Path, work_dir: Path, tmp_dir: Path) -> dict:
    """Build physical Calibre contract for a FreePDK45 layout using env/template config."""
    return load_or_build_request(
        target_gds=layout_path,
        gauges_json=gauges_path,
        recipe_path=recipe_path,
        target_layer=int(case_meta["target_layer"][0]),
        work_dir=work_dir,
        tmpdir=tmp_dir,
        max_concurrent_jobs=8,
        vpevolve_repo=REPO,
    )


def prepare_one_case(case_meta: dict) -> dict:
    cid = case_meta["case_id"]
    assert cid not in LOCKED_UNSEEN, "REFUSING TO TOUCH UNSEEN CASE: " + cid
    clips_root = Path("./arena_work/clips") / cid
    clips_root.mkdir(parents=True, exist_ok=True)

    case_dir = get_layouts_dir() / "cases" / cid
    full_gds = (case_dir / "layout.gds").resolve()
    r0_svrf = (clips_root / "R0.svrf").resolve()
    r0_svrf.write_text(render_svrf_for_model(case_dir / "R0.svrf"), encoding="utf-8")
    layer = int(case_meta["target_layer"][0])

    # 1. Run full R0 once if not already cached
    r0_work = clips_root / "full_r0"
    r0_work.mkdir(parents=True, exist_ok=True)
    r0_resp_path = r0_work / "response.json"
    full_gauges = clips_root / "full_gauges.json"
    if not full_gauges.exists():
        measurement.freeze(full_gds, full_gauges, layer, case_meta["core_bbox_um"])

    t0 = time.perf_counter()
    if not r0_resp_path.exists():
        tmp_dir = Path("./tmp/enmem_prep_%s_r0" % cid)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        req = build_base_contract(case_meta, full_gds, full_gauges, r0_svrf, r0_work, tmp_dir)
        req_path = r0_work / "request.json"
        req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")
        physical.backend(req_path, r0_resp_path)
    r0_resp = json.loads(r0_resp_path.read_text(encoding="utf-8"))
    r0_wall = round(time.perf_counter() - t0, 1)

    # 2. Pick top-2 spatially distinct hotspots (>= 1.5 um apart) inside full core
    picked = []
    for h in r0_resp.get("hotspots") or []:
        hx, hy = float(h["x_um"]), float(h["y_um"])
        if all(abs(hx - p["x_um"]) > 1.5 or abs(hy - p["y_um"]) > 1.5 for p in picked):
            picked.append(h)
        if len(picked) == 2:
            break

    clip_entries = []
    for idx, h in enumerate(picked, start=1):
        hx, hy = float(h["x_um"]), float(h["y_um"])
        core = [round(hx - 0.5, 4), round(hy - 0.5, 4), round(hx + 0.5, 4), round(hy + 0.5, 4)]
        cdir = clips_root / ("clip_%d" % idx)
        cdir.mkdir(parents=True, exist_ok=True)
        cgds = cdir / "layout.gds"
        cgauges = cdir / "gauges.json"
        cbox, _ = clip_gds_with_halo(full_gds, cgds, core, halo_um=2.0)
        measurement.freeze(cgds, cgauges, layer, core)

        # Verify R0 on the clip once
        c_r0_work = cdir / "r0_verify"
        c_r0_work.mkdir(parents=True, exist_ok=True)
        c_resp_path = c_r0_work / "response.json"
        if not c_resp_path.exists():
            tmp_dir = Path("./tmp/enmem_prep_%s_c%d" % (cid, idx))
            tmp_dir.mkdir(parents=True, exist_ok=True)
            req = build_base_contract(case_meta, cgds, cgauges, r0_svrf, c_r0_work, tmp_dir)
            req_path = c_r0_work / "request.json"
            req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")
            physical.backend(req_path, c_resp_path)
        c_resp = json.loads(c_resp_path.read_text(encoding="utf-8"))
        cm = c_resp.get("metrics") or {}
        clip_entries.append(
            {
                "clip_id": "%s_hs%d" % (cid, idx),
                "case_id": cid,
                "domain": case_meta["domain"],
                "pattern_family": case_meta["pattern_family"],
                "target_layer": layer,
                "clip_gds": str(cgds),
                "clip_gauges": str(cgauges),
                "full_gds": str(full_gds),
                "full_gauges": str(full_gauges),
                "r0_svrf": str(r0_svrf),
                "core_bbox_um": core,
                "clip_box_um": cbox,
                "full_r0_metrics": r0_resp.get("metrics") or {},
                "clip_r0_metrics": cm,
                "clip_r0_hotspots": (c_resp.get("hotspots") or [])[:5],
                "full_hs_epe_nm": round(float(h["magnitude_epe_nm"]), 3),
                "clip_r0_max_epe_nm": round(float(cm.get("edge_normal_max_epe_nm") or 0.0), 3),
            }
        )
        # Clean heavy GDS output from r0_verify to keep disk small
        for junk in [c_r0_work / "calibre_results.gds", c_r0_work / "cali_res"]:
            if junk.is_file():
                junk.unlink()
            elif junk.is_dir():
                import shutil
                shutil.rmtree(junk, ignore_errors=True)

    # Clean heavy GDS output from full_r0 too (keep response.json!)
    for junk in [r0_work / "calibre_results.gds", r0_work / "cali_res"]:
        if junk.is_file():
            junk.unlink()
        elif junk.is_dir():
            import shutil
            shutil.rmtree(junk, ignore_errors=True)

    print(
        "  [DONE] %-10s (%s/%-11s) full_R0=%.2fnm (%ss) -> %d clips: %s"
        % (
            cid,
            case_meta["domain"],
            case_meta["pattern_family"],
            float((r0_resp.get("metrics") or {}).get("edge_normal_max_epe_nm") or 0.0),
            r0_wall,
            len(clip_entries),
            [(c["clip_id"], c["full_hs_epe_nm"], c["clip_r0_max_epe_nm"]) for c in clip_entries],
        ),
        flush=True,
    )
    return {"case_id": cid, "clips": clip_entries}


def main() -> None:
    metas = [c for c in load_cases_catalog() if c["case_id"] in TRAIN_CASES]
    assert len(metas) == 16, "Expected 16 training cases, got %d" % len(metas)
    assert all(c["case_id"] not in LOCKED_UNSEEN for c in metas)

    print("=== PREPARING 32 PHYSICAL ±2.0um CLIP ARENAS ACROSS 16 TRAINING LAYOUTS (7-WAY PARALLEL) ===", flush=True)
    t0 = time.perf_counter()
    all_clips = []
    with ProcessPoolExecutor(max_workers=7) as pool:
        for res in pool.map(prepare_one_case, metas):
            all_clips.extend(res["clips"])

    manifest_path = Path("./arena_work/clips/arena_clips_manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "n_cases": len(metas),
                "n_clips": len(all_clips),
                "locked_unseen_excluded": sorted(LOCKED_UNSEEN),
                "clips": all_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "\nALL %d CLIPS READY IN %.1fs -> %s" % (len(all_clips), time.perf_counter() - t0, manifest_path),
        flush=True,
    )


if __name__ == "__main__":
    main()
