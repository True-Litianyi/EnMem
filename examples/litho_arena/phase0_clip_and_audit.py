"""Phase 0 Feasibility Test:
1. Inventory of all available GDS layouts & sizes.
2. Optional raw trial trace uniqueness and schema audit.
3. Direct Calibre RDB (EPE .rdb & MRC .db) parser -> ±2.0 um Optical-Halo GDS Clipper.
4. Real Calibre OPC + Litho + MRC benchmark:
   - Exact wall-clock speedup vs full 20x20 um window
   - Absolute EPE fidelity: |MaxEPE_clip(R0) - MaxEPE_full_core(R0)|
   - Recipe-delta fidelity: |dEPE_clip(R0 -> R_best) - dEPE_full_core(R0 -> R_best)|
5. Real Calibre concurrency probe: 4-way parallel & 8-way parallel clips!
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import klayout.db as pya

import argparse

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
from enmem.litho_vpe.rdb_clipper import clip_gds_with_halo, parse_calibre_rdb  # noqa: E402

REPO = ensure_vpevolve()
from vpevolve.environment import measurement, physical  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Case Inventory & Historical Data Audit
# ---------------------------------------------------------------------------
def inventory_cases() -> list[dict]:
    rows = []
    for p in sorted((get_layouts_dir() / "cases").glob("*/layout.gds")):
        ly = pya.Layout()
        ly.read(str(p))
        top = ly.top_cell()
        bb = top.dbbox()
        rows.append(
            {
                "case": p.parent.name,
                "top_cell": top.name,
                "width_um": round(bb.width(), 2),
                "height_um": round(bb.height(), 2),
                "area_um2": round(bb.width() * bb.height(), 1),
            }
        )
    print("=== 0. AVAILABLE CASES & GDS SIZES (%d cases) ===" % len(rows), flush=True)
    for r in rows[:10]:
        print(
            "  %-20s %6.1f x %6.1f um (%6.0f um^2) top=%s"
            % (r["case"], r["width_um"], r["height_um"], r["area_um2"], r["top_cell"]),
            flush=True,
        )
    if len(rows) > 10:
        areas = sorted(set(r["area_um2"] for r in rows))
        print("  ... total %d cases; distinct areas (um^2): %s" % (len(rows), areas), flush=True)
    return rows


def audit_historical_data(paper_data_dir: Path | None = None, bundle_path: Path | None = None) -> dict:
    # A. Optional raw VPEvolve trial audit
    ev_files = list(paper_data_dir.rglob("evidence/trial-*.json")) if paper_data_dir and paper_data_dir.exists() else []
    contracts, cases, statuses = Counter(), Counter(), Counter()
    paper_pairs = set()
    deltas = []
    qfail_n = 0
    paper_pair_meta = {}
    for p in ev_files:
        try:
            e = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ctx = e.get("context") or {}
        contracts[str(ctx.get("contract_sha256", "none"))[:10]] += 1
        c = ctx.get("case") or {}
        cases[c.get("case_id", "unknown")] += 1
        statuses[e.get("status", "none")] += 1
        pr = (e.get("parent_recipe") or {}).get("sha256")
        cr = (e.get("child_recipe") or {}).get("sha256")
        bef = (e.get("before") or {}).get("edge_normal_max_epe_nm")
        aft = (e.get("after") or {}).get("edge_normal_max_epe_nm")
        feas = (e.get("decision") or {}).get("assessment", {}).get("feasible", True)
        is_qfail = (not feas) or (e.get("status") == "evaluation_failed")
        if is_qfail:
            qfail_n += 1
        delta = (bef - aft) if (bef is not None and aft is not None and feas) else None
        if delta is not None:
            deltas.append(delta)
        if pr and cr:
            key = (c.get("case_id"), pr, cr)
            paper_pairs.add(key)
            if key not in paper_pair_meta:
                paper_pair_meta[key] = {"qfail": is_qfail, "delta": delta}
    deltas.sort(reverse=True)
    u_deltas = sorted([v["delta"] for v in paper_pair_meta.values() if v["delta"] is not None], reverse=True)
    u_qfail = sum(1 for v in paper_pair_meta.values() if v["qfail"])

    # B. Optional source bundle overlap check
    bundle_pairs = set()
    bundle_n = 0
    if bundle_path is not None:
        b = json.loads(bundle_path.read_text(encoding="utf-8"))
        rows = b.get("trials") or b.get("records") or (b if isinstance(b, list) else [])
        bundle_n = len(rows)
        for r in rows:
            cid = (r.get("case") or {}).get("case_id") or r.get("case_id")
            pr = (r.get("parent_recipe") or {}).get("sha256") or r.get("parent_recipe_sha256")
            cr = (r.get("child_recipe") or {}).get("sha256") or r.get("child_recipe_sha256")
            if cid and pr and cr:
                bundle_pairs.add((cid, pr, cr))

    out = {
        "paper_data_files": len(ev_files),
        "paper_unique_case_parent_child": len(paper_pairs),
        "bundle_records": bundle_n,
        "bundle_unique_case_parent_child": len(bundle_pairs),
        "union_unique_case_parent_child": len(paper_pairs | bundle_pairs),
        "overlap_pairs": len(paper_pairs & bundle_pairs),
        "unique_contracts": len(contracts),
        "top_contracts": contracts.most_common(5),
        "unique_cases": len(cases),
        "statuses": dict(statuses),
        "quality_failed": qfail_n,
        "unique_quality_failed": u_qfail,
        "feasible_with_delta": len(deltas),
        "unique_feasible_with_delta": len(u_deltas),
        "unique_improved_gt_0_1nm": sum(1 for d in u_deltas if d > 0.1),
        "unique_strong_improved_ge_1_0nm": sum(1 for d in u_deltas if d >= 1.0),
        "unique_strong_improved_ge_3_0nm": sum(1 for d in u_deltas if d >= 3.0),
        "unique_top5_deltas_nm": [round(x, 2) for x in u_deltas[:5]],
    }
    print("\n=== 1. DATA QUALITY AUDIT ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


# (parse_calibre_rdb & clip_gds_with_halo imported from enmem.litho_vpe.rdb_clipper)


def max_epe_in_core(response_json: dict, core_bbox_um: list[float]) -> tuple[float | None, int]:
    """Compute max EPE among hotspots in full-window response.json whose (x, y) falls inside core."""
    vals = []
    for h in response_json.get("hotspots") or []:
        hx, hy = float(h["x_um"]), float(h["y_um"])
        if core_bbox_um[0] <= hx <= core_bbox_um[2] and core_bbox_um[1] <= hy <= core_bbox_um[3]:
            vals.append(float(h["magnitude_epe_nm"]))
    return (max(vals) if vals else None), len(vals)


def run_one_clip_job(job: dict) -> dict:
    """Execute one real Calibre OPC+Litho+MRC evaluation on a clipped GDS."""
    work = Path(job["work_dir"]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("./tmp/enmem_clip_%s" % job["name"])
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clip_gds = Path(job["clip_gds"]).resolve()
    clip_gauges = work / "gauges.json"
    layer = int(job["target_layer"])
    measurement.freeze(clip_gds, clip_gauges, layer, job["core_bbox_um"])

    req = load_or_build_request(
        target_gds=clip_gds,
        gauges_json=clip_gauges,
        recipe_path=Path(job["recipe_path"]).resolve(),
        target_layer=layer,
        work_dir=work,
        tmpdir=tmp_dir,
        max_concurrent_jobs=int(job["concurrency"]),
        vpevolve_repo=REPO,
    )

    req_path = work / "request.json"
    res_path = work / "response.json"
    req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    try:
        physical.backend(req_path, res_path)
        dt = time.perf_counter() - t0
        resp = json.loads(res_path.read_text(encoding="utf-8"))
        m = resp.get("metrics") or {}
        clip_max = m.get("edge_normal_max_epe_nm")
        full_ref = job["full_core_epe_nm"]
        return {
            "name": job["name"],
            "ok": True,
            "measurement_valid": resp.get("measurement_valid"),
            "hard_feasible": resp.get("hard_feasible"),
            "wall_s": round(dt, 2),
            "clip_area_um2": job["clip_area_um2"],
            "full_core_epe_nm": round(full_ref, 3) if full_ref is not None else None,
            "clip_max_epe_nm": round(clip_max, 3) if clip_max is not None else None,
            "clip_mean_epe_nm": round(m.get("edge_normal_mean_epe_nm", 0.0), 3),
            "clip_mrc": m.get("mrc_total_result_count"),
            "abs_epe_err_nm": round(abs(clip_max - full_ref), 3) if (clip_max is not None and full_ref is not None) else None,
        }
    except Exception as exc:
        return {
            "name": job["name"],
            "ok": False,
            "wall_s": round(time.perf_counter() - t0, 2),
            "error": str(exc),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify ±2.0um optical-halo GDS clipping + Calibre concurrency.")
    ap.add_argument("--case", default="metal_07")
    ap.add_argument("--out-dir", default="./arena_work/phase0")
    ap.add_argument("--paper-data-dir", default="")
    ap.add_argument("--alt-recipe", default="", help="Optional modified SVRF recipe to verify delta-EPE fidelity")
    args = ap.parse_args()

    arena_root = Path(args.out_dir)
    arena_root.mkdir(parents=True, exist_ok=True)

    cases_inv = inventory_cases()
    paper_dir = Path(args.paper_data_dir) if args.paper_data_dir else None
    audit = audit_historical_data(paper_data_dir=paper_dir)

    case_meta = next(c for c in load_cases_catalog() if c["case_id"] == args.case)
    case_dir = get_layouts_dir() / "cases" / args.case
    src_gds = (case_dir / "layout.gds").resolve()
    full_core = list(case_meta["core_bbox_um"])
    layer = int(case_meta["target_layer"][0])

    r0_dir = arena_root / "full_r0"
    r0_dir.mkdir(parents=True, exist_ok=True)
    r0_svrf = r0_dir / "R0.svrf"
    r0_svrf.write_text(render_svrf_for_model(case_dir / "R0.svrf"), encoding="utf-8")
    full_gauges = r0_dir / "full_gauges.json"
    if not full_gauges.exists():
        measurement.freeze(src_gds, full_gauges, layer, full_core)

    r0_resp_path = r0_dir / "response.json"
    full_r0_wall_s = None
    if not r0_resp_path.exists():
        tmp_dir = Path("./tmp/enmem_phase0_r0")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        req = load_or_build_request(
            target_gds=src_gds,
            gauges_json=full_gauges,
            recipe_path=r0_svrf,
            target_layer=layer,
            work_dir=r0_dir,
            tmpdir=tmp_dir,
            max_concurrent_jobs=8,
            vpevolve_repo=REPO,
        )
        req_p = r0_dir / "request.json"
        req_p.write_text(json.dumps(req, indent=2), encoding="utf-8")
        t0_r0 = time.perf_counter()
        physical.backend(req_p, r0_resp_path)
        full_r0_wall_s = round(time.perf_counter() - t0_r0, 2)
    r0_resp = json.loads(r0_resp_path.read_text(encoding="utf-8"))
    best_trial_name, best_trial_epe, best_trial_dir = None, None, None

    print("\n=== 2. DIRECT CALIBRE RDB PARSING TEST (metal_07 R0) ===", flush=True)
    rdb_files = sorted((r0_dir / "cali_res").glob("*_epe_nominal_properties.rdb"))
    mrc_files = sorted((r0_dir / "cali_res").glob("*_mrc_*.db"))
    rdb_items = parse_calibre_rdb(rdb_files[0], core_bbox_um=full_core) if rdb_files else []
    rdb_items.sort(key=lambda x: x["max_magnitude_nm"] or 0.0, reverse=True)
    mrc_counts = {mf.name: len(parse_calibre_rdb(mf, core_bbox_um=full_core)) for mf in mrc_files}
    print(
        "  Parsed RDB %s -> %d EPE violations inside full core; top violation=%.2fnm @ (%.3f, %.3f)"
        % (
            rdb_files[0].name if rdb_files else "NONE",
            len(rdb_items),
            rdb_items[0]["max_magnitude_nm"] if rdb_items else -1,
            rdb_items[0]["cx_um"] if rdb_items else -1,
            rdb_items[0]["cy_um"] if rdb_items else -1,
        ),
        flush=True,
    )
    print("  Parsed MRC .db violation counts inside full core:", mrc_counts, flush=True)
    print(
        "  Full 20x20um R0 Calibre REAL TIME: %ss | R0 MaxEPE=%.2fnm | Best trial %s MaxEPE=%.2fnm"
        % (full_r0_wall_s, r0_resp["metrics"]["edge_normal_max_epe_nm"], best_trial_name, best_trial_epe),
        flush=True,
    )

    # Pick top-8 spatially distinct hotspots from R0 (using RDB/response hotspots inside full_core)
    picked = []
    for h in r0_resp["hotspots"]:
        hx, hy = float(h["x_um"]), float(h["y_um"])
        if all(abs(hx - p["x_um"]) > 1.2 or abs(hy - p["y_um"]) > 1.2 for p in picked):
            picked.append(h)
        if len(picked) == 8:
            break

    print("\n=== 3. ±2.0um OPTICAL-HALO CLIP FIDELITY & SPEEDUP TEST ===", flush=True)
    jobs = []
    for idx, h in enumerate(picked, start=1):
        hx, hy = float(h["x_um"]), float(h["y_um"])
        core = [round(hx - 0.5, 4), round(hy - 0.5, 4), round(hx + 0.5, 4), round(hy + 0.5, 4)]
        clip_gds = arena_root / ("clip_hs%d.gds" % idx)
        cbox, obox = clip_gds_with_halo(src_gds, clip_gds, core, halo_um=2.0)
        area = round((cbox[2] - cbox[0]) * (cbox[3] - cbox[1]), 2)
        full_area = round((obox[2] - obox[0]) * (obox[3] - obox[1]), 2)
        core_max, core_n = max_epe_in_core(r0_resp, core)
        jobs.append(
            {
                "name": "hs%d_r0" % idx,
                "work_dir": str(arena_root / ("run_hs%d_r0" % idx)),
                "clip_gds": str(clip_gds),
                "core_bbox_um": core,
                "clip_box_um": cbox,
                "clip_area_um2": area,
                "full_area_um2": full_area,
                "full_core_epe_nm": core_max if core_max is not None else float(h["magnitude_epe_nm"]),
                "target_layer": layer,
                "recipe_path": str(r0_svrf),
                "concurrency": 8,
            }
        )
        if idx <= 4:
            print(
                "  hs%d: center=(%.2f, %.2f) full_core_EPE=%.2fnm (%d hs in core) | clip=%.1fum^2 (%.1fx smaller than %.0fum^2)"
                % (idx, hx, hy, jobs[-1]["full_core_epe_nm"], core_n, area, full_area / max(1.0, area), full_area),
                flush=True,
            )

    # 3a. Solo clip run on hs1 with R0
    solo_r0 = run_one_clip_job(jobs[0])
    print("SOLO CLIP (R0, hs1):", json.dumps(solo_r0, indent=2), flush=True)

    # 3b. Recipe-delta fidelity test on the SAME hs1 clip using best_trial_dir recipe!
    delta_fidelity = None
    if args.alt_recipe and Path(args.alt_recipe).exists():
        best_job = copy.deepcopy(jobs[0])
        best_job["name"] = "hs1_alt"
        best_job["work_dir"] = str(arena_root / "run_hs1_alt")
        best_job["recipe_path"] = str(Path(args.alt_recipe).resolve())
        best_job["full_core_epe_nm"] = None
        solo_best = run_one_clip_job(best_job)
        delta_fidelity = {"alt_recipe": args.alt_recipe, "solo_best": solo_best}
        print("ALT RECIPE CLIP TEST:", json.dumps(delta_fidelity, indent=2), flush=True)

    # 4. 4-Way Parallel Calibre Concurrency Test
    print("\n=== 4. 4-WAY PARALLEL CALIBRE CONCURRENCY TEST ===", flush=True)
    par4_jobs = []
    for j in jobs[:4]:
        pj = copy.deepcopy(j)
        pj["name"] = j["name"] + "_par4"
        pj["work_dir"] = str(arena_root / ("run_" + pj["name"]))
        par4_jobs.append(pj)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        par4_res = list(pool.map(run_one_clip_job, par4_jobs))
    par4_wall = round(time.perf_counter() - t0, 2)
    par4_ok = sum(1 for r in par4_res if r.get("ok"))
    print(
        "4-WAY RESULT: %d/4 ok | wall=%.2fs | effective=%.2fs/clip (%.1f clips/min)"
        % (par4_ok, par4_wall, par4_wall / 4.0, 4.0 * 60.0 / max(1.0, par4_wall)),
        flush=True,
    )
    for r in par4_res:
        print(" ", json.dumps(r), flush=True)

    # 5. 8-Way Parallel Calibre Concurrency Test (if 4-way passed cleanly!)
    par8_wall, par8_res = None, []
    if par4_ok == 4:
        print("\n=== 5. 8-WAY PARALLEL CALIBRE CONCURRENCY TEST ===", flush=True)
        par8_jobs = []
        for j in jobs[:8]:
            pj = copy.deepcopy(j)
            pj["name"] = j["name"] + "_par8"
            pj["work_dir"] = str(arena_root / ("run_" + pj["name"]))
            par8_jobs.append(pj)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8) as pool:
            par8_res = list(pool.map(run_one_clip_job, par8_jobs))
        par8_wall = round(time.perf_counter() - t0, 2)
        par8_ok = sum(1 for r in par8_res if r.get("ok"))
        print(
            "8-WAY RESULT: %d/8 ok | wall=%.2fs | effective=%.2fs/clip (%.1f clips/min)"
            % (par8_ok, par8_wall, par8_wall / 8.0, 8.0 * 60.0 / max(1.0, par8_wall)),
            flush=True,
        )
        for r in par8_res:
            print(" ", json.dumps(r), flush=True)

    out = {
        "cases_count": len(cases_inv),
        "cases_sample": cases_inv[:10],
        "audit": audit,
        "rdb_epe_count_in_core": len(rdb_items),
        "rdb_mrc_counts_in_core": mrc_counts,
        "full_r0_calibre_real_s": full_r0_wall_s,
        "solo_r0": solo_r0,
        "delta_fidelity": delta_fidelity,
        "parallel_4way_wall_s": par4_wall,
        "parallel_4way": par4_res,
        "parallel_8way_wall_s": par8_wall,
        "parallel_8way": par8_res,
    }
    (arena_root / "phase0_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nPHASE0_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
