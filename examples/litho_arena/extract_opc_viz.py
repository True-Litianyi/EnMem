"""Run 2 parallel 32s real Calibre clips (R0 vs Litho-Arena elite) on metal_03_hs2
and extract exact KLayout GDS polygons (Target, OPC Mask, SRAF, Nominal Wafer Contour, PV-Band)
for publication-grade OPC lithography visualization.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import klayout.db as pya

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import DEFAULT_DATA_DIR, ensure_vpevolve, load_or_build_request  # noqa: E402

REPO = ensure_vpevolve()
from vpevolve.environment import physical  # noqa: E402


def region_to_polys(ly: pya.Layout, top: pya.Cell, layer_num: int, clip_box_um: list[float] | None = None) -> list[list[list[float]]]:
    li = ly.find_layer(layer_num, 0)
    if li is None:
        return []
    reg = pya.Region(top.begin_shapes_rec(li))
    reg.merge()
    if clip_box_um is not None:
        bx = pya.Box(
            int(round(clip_box_um[0] / ly.dbu)),
            int(round(clip_box_um[1] / ly.dbu)),
            int(round(clip_box_um[2] / ly.dbu)),
            int(round(clip_box_um[3] / ly.dbu)),
        )
        reg = reg & pya.Region(bx)
    out = []
    for p in reg.each():
        hull = [[round(pt.x * ly.dbu, 5), round(pt.y * ly.dbu, 5)] for pt in p.each_point_hull()]
        if len(hull) >= 3:
            out.append(hull)
    return out


def run_one_viz(job: dict) -> dict:
    work = Path(job["work_dir"]).resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("./tmp/enmem_viz_%s" % job["tag"])
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    recipe_p = work / "recipe.svrf"
    recipe_p.write_text(job["deck"], encoding="utf-8")

    req = load_or_build_request(
        target_gds=Path(job["clip_gds"]),
        gauges_json=Path(job["clip_gauges"]),
        recipe_path=recipe_p,
        target_layer=int(job["target_layer"]),
        work_dir=work,
        tmpdir=tmp_dir,
        max_concurrent_jobs=4,
        vpevolve_repo=REPO,
    )

    req_p = work / "request.json"
    res_p = work / "response.json"
    req_p.write_text(json.dumps(req, indent=2), encoding="utf-8")
    physical.backend(req_p, res_p)

    resp = json.loads(res_p.read_text(encoding="utf-8"))
    ly = pya.Layout()
    ly.read(str(work / "calibre_results.gds"))
    top = ly.top_cell()
    zbox = job["zoom_box_um"]

    layers_out = {
        "target_30": region_to_polys(ly, top, 30, zbox),
        "opc_mask_101": region_to_polys(ly, top, 101, zbox),
        "sraf_40": region_to_polys(ly, top, 40, zbox),
        "wafer_nom_5": region_to_polys(ly, top, 5, zbox),
        "pv_band_6": region_to_polys(ly, top, 6, zbox),
    }
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "tag": job["tag"],
        "metrics": resp.get("metrics") or {},
        "top_hotspot": (resp.get("hotspots") or [{}])[0],
        "layers": layers_out,
    }


def main() -> None:
    manifest = json.loads(Path("./arena_work/clips/arena_clips_manifest.json").read_text(encoding="utf-8"))
    elite = json.loads(Path("./arena_work/elite_bank.json").read_text(encoding="utf-8"))

    target_clip_id = "metal_03_hs2"
    clip = next(c for c in manifest["clips"] if c["clip_id"] == target_clip_id)
    eb = elite[target_clip_id]

    hs0 = clip["clip_r0_hotspots"][0]
    hx, hy = float(hs0["x_um"]), float(hs0["y_um"])
    # Export the ENTIRE 5x5 um optical-halo clip so users can freely pan & zoom in the browser!
    zbox = [round(v, 4) for v in clip["clip_box_um"]]

    # Extract full layout target polygons for Panel (a)
    full_ly = pya.Layout()
    full_ly.read(clip["full_gds"])
    full_top = full_ly.top_cell()
    full_bb = full_top.dbbox()
    full_target_polys = region_to_polys(full_ly, full_top, int(clip["target_layer"]), None)

    r0_deck = Path(clip["r0_svrf"]).read_text(encoding="utf-8")
    jobs = [
        {
            "tag": "r0",
            "work_dir": "./arena_work/scratch/viz_r0",
            "clip_gds": clip["clip_gds"],
            "clip_gauges": clip["clip_gauges"],
            "target_layer": clip["target_layer"],
            "deck": r0_deck,
            "zoom_box_um": zbox,
        },
        {
            "tag": "elite",
            "work_dir": "./arena_work/scratch/viz_elite",
            "clip_gds": clip["clip_gds"],
            "clip_gauges": clip["clip_gauges"],
            "target_layer": clip["target_layer"],
            "deck": eb["deck"],
            "zoom_box_um": zbox,
        },
    ]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_one_viz, jobs))
    by_tag = {r["tag"]: r for r in results}

    payload = {
        "clip_id": target_clip_id,
        "case_id": clip["case_id"],
        "domain": clip["domain"],
        "pattern_family": clip["pattern_family"],
        "full_bbox_um": [full_bb.left, full_bb.bottom, full_bb.right, full_bb.top],
        "core_bbox_um": clip["core_bbox_um"],
        "clip_box_um": clip["clip_box_um"],
        "zoom_box_um": zbox,
        "hotspot_xy_um": [hx, hy],
        "full_target_polys": full_target_polys,
        "r0": by_tag["r0"],
        "elite": by_tag["elite"],
        "elite_round_tag": eb.get("round_tag"),
    }
    out_p = DEFAULT_DATA_DIR / "opc_visual_polygons.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload), encoding="utf-8")
    print(
        "DONE in %.1fs | R0 MaxEPE=%.2fnm -> Elite MaxEPE=%.2fnm | saved %s (%.1f KB)"
        % (
            time.perf_counter() - t0,
            by_tag["r0"]["metrics"].get("edge_normal_max_epe_nm", -1),
            by_tag["elite"]["metrics"].get("edge_normal_max_epe_nm", -1),
            out_p,
            out_p.stat().st_size / 1024.0,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
