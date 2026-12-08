"""Step 5: Fair Real-Calibre Head-to-Head Showdown on Permanently Locked Unseen `very_dense` Layouts.

Compares 4 arms under IDENTICAL LLM Actor and IDENTICAL Full-Window Calibre budget (12 trials/layout):
  1. baseline   : Unmodified LLM Actor picks its own #1 choice (candidates[0])
  2. enmem_v0   : 435M Black-Box EnMem-VPE V0 (0h seed) re-ranks the Actor's 8 proposals
  3. enmem_v2   : 435M Black-Box EnMem-VPE V2 (10h Arena) re-ranks the Actor's 8 proposals
  4. enmem_v4   : 435M Black-Box EnMem-VPE V4 (28h Arena) re-ranks the Actor's 8 proposals

Zero plaintext experience cards exposed; strictly runs on the 4 permanently locked unseen `very_dense` layouts:
  metal_09, metal_10, poly_09, poly_10
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import (  # noqa: E402
    DEFAULT_CHECKPOINTS_DIR,
    call_openai_chat,
    ensure_vpevolve,
    get_layouts_dir,
    load_cases_catalog,
    load_or_build_request,
    query_enmem_scorer,
    render_svrf_for_model,
)
from enmem.litho_vpe.serializer import (  # noqa: E402
    extract_knobs_from_svrf,
    serialize_transition,
    unified_svrf_diff as unified_diff,
)
from litho_arena import (  # noqa: E402
    QUALITY_RATIO,
    eval_calibre_job,
    sha256_text,
    summarize_hotspots,
)

REPO = ensure_vpevolve()
from vpevolve.environment import measurement  # noqa: E402
from vpevolve.environment.kernels.operations import apply_operations, catalog  # noqa: E402

UNSEEN_CASES = ["metal_09", "metal_10", "poly_09", "poly_10"]


def prepare_unseen_r0(case_meta: dict, root: Path) -> dict:
    cid = case_meta["case_id"]
    cdir = root / "r0_cache" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    case_assets = get_layouts_dir() / "cases" / cid
    full_gds = (case_assets / "layout.gds").resolve()
    r0_svrf = (cdir / "R0.svrf").resolve()
    r0_svrf.write_text(render_svrf_for_model(case_assets / "R0.svrf"), encoding="utf-8")

    layer = int(case_meta["target_layer"][0])
    full_gauges = (cdir / "full_gauges.json").resolve()
    if not full_gauges.exists():
        measurement.freeze(full_gds, full_gauges, layer, case_meta["core_bbox_um"])

    r0_resp_path = cdir / "r0_response.json"
    if not r0_resp_path.exists():
        from vpevolve.environment import physical  # noqa: E402

        work = cdir / "r0_work"
        work.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path("./tmp/enmem_showdown_r0_%s" % cid)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        req = load_or_build_request(
            target_gds=full_gds,
            gauges_json=full_gauges,
            recipe_path=r0_svrf,
            target_layer=layer,
            work_dir=work,
            tmpdir=tmp_dir,
            max_concurrent_jobs=8,
            vpevolve_repo=REPO,
        )
        req_p = work / "request.json"
        res_p = work / "response.json"
        req_p.write_text(json.dumps(req, indent=2), encoding="utf-8")
        physical.backend(req_p, res_p)
        resp = json.loads(res_p.read_text(encoding="utf-8"))
        r0_resp_path.write_text(
            json.dumps({"metrics": resp.get("metrics") or {}, "hotspots": (resp.get("hotspots") or [])[:8]}, indent=2),
            encoding="utf-8",
        )
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    r0_data = json.loads(r0_resp_path.read_text(encoding="utf-8"))
    return {
        "case_id": cid,
        "domain": case_meta["domain"],
        "pattern_family": case_meta["pattern_family"],
        "target_layer": layer,
        "full_gds": str(full_gds),
        "full_gauges": str(full_gauges),
        "r0_svrf": str(r0_svrf),
        "r0_metrics": r0_data["metrics"],
        "r0_hotspots": r0_data["hotspots"],
    }


def propose_8_actor_candidates(
    parent_deck: str,
    domain: str,
    pattern_family: str,
    cur_metrics: dict,
    hotspots: List[dict],
    history: List[str],
    seen_shas: set,
    llm_url: str,
    llm_model: str,
    n_cands: int = 8,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Ask 100B Actor for 8 ranked legal SVRF candidate edits (index 0 = Actor's own top pick)."""
    cat = catalog(parent_deck)
    cat_text = "\n".join("  id=%s | %s | %s" % (r["id"], r["scope"], r["line"]) for r in cat)
    hs_text = summarize_hotspots(hotspots)
    hist_text = "\n".join(history[-8:]) if history else "(Round 1 from R0)"

    prompt = (
        "You are an expert semiconductor OPC lithography engineer optimizing a Calibre SVRF recipe on a %s (%s) layout.\n"
        "Current incumbent metrics: max_epe=%.2fnm, mean_epe=%.3fnm, p95=%.2fnm, pvb=%.5fum, mrc=%s, sraf_err=%s\n"
        "Top hotspots: %s\n"
        "Optimization history so far:\n%s\n\n"
        "Editable SVRF catalog (ONLY use exact target ids, action='replace'):\n%s\n\n"
        "Propose %d DISTINCT, high-quality candidate SVRF edits ranked from your #1 best choice to #%d.\n"
        "Objective: minimize max_epe as far as possible while keeping mrc=0, sraf_err=0, and mean_epe/pvb <= 1.05x R0.\n"
        "Include a diverse range of strategies (e.g., feedback schedules, max_opc_move/max_iter_movement, fragment_max/min, "
        "OPC_ITERATION, jog controls, SRAF tuning, multi-knob combinations). Do NOT repeat failed moves from history.\n"
        "Return ONLY valid JSON: {\"candidates\": [{\"rationale\": \"...\", "
        "\"operations\": [{\"target\": \"128\", \"action\": \"replace\", \"lines\": [\"max_opc_move 0.075\"]}]}]}"
    ) % (
        domain,
        pattern_family,
        float(cur_metrics.get("edge_normal_max_epe_nm") or 0.0),
        float(cur_metrics.get("edge_normal_mean_epe_nm") or 0.0),
        float(cur_metrics.get("edge_normal_p95_epe_nm") or 0.0),
        float(cur_metrics.get("pv_band_area_per_target_edge_um") or 0.0),
        str(cur_metrics.get("mrc_total_result_count", 0)),
        str(cur_metrics.get("sraf_printability_violation_count", 0)),
        hs_text,
        hist_text,
        cat_text,
        n_cands,
        n_cands,
    )

    out: List[Tuple[str, str]] = []
    local_seen = set(seen_shas)
    for attempt in range(2):
        try:
            data = call_openai_chat(
                llm_url,
                llm_model,
                [{"role": "user", "content": prompt}],
                temperature=0.45 if attempt == 0 else 0.75,
                max_tokens=2200,
                seed=seed + attempt,
                timeout=60,
            )
            content = data["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", content, flags=re.S)
            if not m:
                continue
            parsed = json.loads(m.group(0))
            for item in parsed.get("candidates") or []:
                ops = item.get("operations") or []
                if not ops:
                    continue
                try:
                    child = apply_operations(parent_deck, ops)
                except Exception:
                    continue
                h = sha256_text(child)
                if h in local_seen:
                    continue
                local_seen.add(h)
                out.append((child, str(item.get("rationale") or "")[:120]))
            if len(out) >= 4:
                break
        except Exception:
            time.sleep(2)
    return out[:n_cands]


def run_one_arm_case(task: dict) -> dict:
    """Run one arm (baseline / enmem_v0 / enmem_v2 / enmem_v4) on one unseen layout for N full-window trials."""
    arm = task["arm"]
    case_info = task["case_info"]
    cid = case_info["case_id"]
    n_trials = task["n_trials"]
    scorer_url = task["scorer_url"]
    llm_url = task["llm_url"]
    llm_model = task["llm_model"]
    out_dir = Path(task["out_dir"]) / arm / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "summary.json"
    if result_file.exists():
        return json.loads(result_file.read_text(encoding="utf-8"))

    r0_deck = Path(case_info["r0_svrf"]).read_text(encoding="utf-8")
    r0_metrics = case_info["r0_metrics"]
    r0_epe = float(r0_metrics["edge_normal_max_epe_nm"])

    cur_deck = r0_deck
    cur_metrics = copy.deepcopy(r0_metrics)
    cur_hotspots = case_info["r0_hotspots"]
    best_epe = r0_epe
    seen_shas = {sha256_text(r0_deck)}
    history: List[str] = []
    traj = []
    n_fail = 0
    t_arm0 = time.perf_counter()

    for t in range(1, n_trials + 1):
        cands = propose_8_actor_candidates(
            cur_deck,
            case_info["domain"],
            case_info["pattern_family"],
            cur_metrics,
            cur_hotspots,
            history,
            seen_shas,
            llm_url,
            llm_model,
            n_cands=8,
            seed=1000 + t * 17,
        )
        if not cands:
            traj.append({"trial": t, "status": "no_legal_proposal", "best_epe_nm": round(best_epe, 3)})
            continue

        pick_idx = 0
        pick_score = None
        if arm != "baseline" and scorer_url:
            parent_knobs = extract_knobs_from_svrf(cur_deck)
            hs_sum = summarize_hotspots(cur_hotspots)
            texts = [
                serialize_transition(
                    domain=case_info["domain"],
                    pattern_family=case_info["pattern_family"],
                    stage="full_window",
                    before_metrics=cur_metrics,
                    parent_knobs=parent_knobs,
                    raw_diff=unified_diff(cur_deck, dk),
                    hotspots_summary=hs_sum,
                    local_rules_count=0,
                )
                for dk, _ in cands
            ]
            skey = task.get("score_key", "utility")
            rule = "ev" if skey == "ev_score" else "linear"
            scores = query_enmem_scorer(scorer_url, texts, decision_rule=rule)
            # Pick highest calibrated score candidate from the Actor's 8 proposals
            pick_idx = max(range(len(scores)), key=lambda i: scores[i].get(skey, scores[i]["utility"]))
            pick_score = scores[pick_idx]

        chosen_deck, chosen_rat = cands[pick_idx]
        seen_shas.add(sha256_text(chosen_deck))

        job = {
            "worker_tag": "sd_%s_%s_t%d" % (arm, cid, t),
            "work_dir": str(out_dir / ("work_t%d" % t)),
            "layout_gds": case_info["full_gds"],
            "gauges_json": case_info["full_gauges"],
            "target_layer": case_info["target_layer"],
            "r0_metrics": r0_metrics,
            "child_deck": chosen_deck,
        }
        res = eval_calibre_job(job)
        after_m = res["metrics"]
        after_epe = float(after_m["edge_normal_max_epe_nm"]) if after_m.get("edge_normal_max_epe_nm") is not None else None
        feasible = bool(res["feasible"] and res["measurement_valid"])
        retained = False
        if not feasible:
            n_fail += 1
            history.append(
                "Trial %d FAILED (%s): %s" % (t, ",".join(res["reasons"][:2]), chosen_rat[:70])
            )
        elif after_epe is not None and after_epe < best_epe - 0.01:
            gain = best_epe - after_epe
            best_epe = after_epe
            cur_deck = chosen_deck
            cur_metrics = after_m
            cur_hotspots = res["hotspots"]
            retained = True
            history.append(
                "Trial %d IMPROVED -%.2fnm -> %.2fnm: %s" % (t, gain, best_epe, chosen_rat[:70])
            )
        else:
            history.append(
                "Trial %d NO_GAIN (after=%.2fnm vs best=%.2fnm): %s"
                % (t, after_epe or -1.0, best_epe, chosen_rat[:70])
            )

        row = {
            "trial": t,
            "n_cands": len(cands),
            "pick_idx": pick_idx,
            "vpe_score": pick_score,
            "feasible": feasible,
            "retained": retained,
            "after_epe_nm": round(after_epe, 3) if after_epe is not None else None,
            "best_epe_nm": round(best_epe, 3),
            "reasons": res["reasons"],
            "wall_s": res["wall_s"],
        }
        traj.append(row)
        print(
            "  [%s | %-8s] t%02d/%02d | pick=%d/%d | after=%s | best=%.2fnm (R0=%.2fnm, gain=%.2fnm) | feas=%s | %.1fs"
            % (
                arm,
                cid,
                t,
                n_trials,
                pick_idx,
                len(cands),
                ("%.2fnm" % after_epe) if after_epe is not None else "ERR",
                best_epe,
                r0_epe,
                r0_epe - best_epe,
                feasible,
                res["wall_s"],
            ),
            flush=True,
        )

    summary = {
        "arm": arm,
        "case_id": cid,
        "domain": case_info["domain"],
        "pattern_family": case_info["pattern_family"],
        "r0_epe_nm": round(r0_epe, 3),
        "final_best_epe_nm": round(best_epe, 3),
        "total_gain_nm": round(r0_epe - best_epe, 3),
        "fail_count": n_fail,
        "fail_rate": round(n_fail / max(1, n_trials), 4),
        "wall_s": round(time.perf_counter() - t_arm0, 1),
        "trajectory": traj,
    }
    result_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _prepare_unseen_wrap(args_pair: Tuple[dict, Path]) -> dict:
    return prepare_unseen_r0(args_pair[0], args_pair[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["baseline", "enmem_v0_ev", "enmem_v2_ev", "enmem_v4_ev"])
    ap.add_argument("--n_trials", type=int, default=12)
    ap.add_argument("--out_dir", default="./arena_work/unseen_showdown")
    ap.add_argument("--llm_url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm_model", default=os.environ.get("OPENAI_MODEL", "your-openai-compatible-model"))
    ap.add_argument("--scorer_base_port", type=int, default=8790)
    ap.add_argument("--score_key", default="ev_score")
    ap.add_argument("--report_name", default="showdown_report.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = [c for c in load_cases_catalog() if c["case_id"] in UNSEEN_CASES]
    assert len(metas) == 4

    print("=== PREPARING R0 FULL-WINDOW BASELINES FOR 4 UNSEEN very_dense LAYOUTS ===", flush=True)
    case_infos = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for info in pool.map(_prepare_unseen_wrap, [(m, out_dir) for m in metas]):
            case_infos[info["case_id"]] = info
            print("  R0 %-10s: max_epe=%.2fnm" % (info["case_id"], info["r0_metrics"]["edge_normal_max_epe_nm"]), flush=True)

    # Map arms to scorer URLs (caller starts scorer or uses /reload on 8790 per arm sequentially,
    # running all 4 unseen layouts in parallel per arm!)
    all_results: Dict[str, List[dict]] = {}
    ckpt_map = {
        tag: str(DEFAULT_CHECKPOINTS_DIR / f"enmem_vpe_435m_{ver}.safetensors")
        for ver in ("v0", "v1", "v2", "v3", "v4")
        for tag in (f"enmem_{ver}", f"enmem_{ver}_ev", f"dlec_{ver}", f"dlec_{ver}_ev")
    }

    scorer_url = "http://127.0.0.1:%d" % args.scorer_base_port
    for arm in args.arms:
        print("\n=== RUNNING SHOWDOWN ARM: %s (4 unseen very_dense layouts in parallel, %d trials each) ===" % (arm, args.n_trials), flush=True)
        if arm != "baseline":
            # Hot-reload the exact checkpoint on the running scorer service
            req = urllib.request.Request(
                scorer_url + "/reload",
                data=json.dumps({"ckpt": ckpt_map[arm]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                print("  Scorer reloaded:", resp.read().decode("utf-8"), flush=True)

        tasks = [
            {
                "arm": arm,
                "case_info": case_infos[cid],
                "n_trials": args.n_trials,
                "scorer_url": "" if arm == "baseline" else scorer_url,
                "score_key": "ev_score" if arm.endswith("_ev") else args.score_key,
                "llm_url": args.llm_url,
                "llm_model": args.llm_model,
                "out_dir": str(out_dir),
            }
            for cid in UNSEEN_CASES
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            arm_res = list(pool.map(run_one_arm_case, tasks))
        all_results[arm] = arm_res

    # Compile final comparison table
    summary_table = {}
    for arm, rows in all_results.items():
        summary_table[arm] = {
            "mean_r0_epe_nm": round(sum(r["r0_epe_nm"] for r in rows) / len(rows), 3),
            "mean_final_epe_nm": round(sum(r["final_best_epe_nm"] for r in rows) / len(rows), 3),
            "mean_gain_nm": round(sum(r["total_gain_nm"] for r in rows) / len(rows), 3),
            "mean_fail_rate": round(sum(r["fail_rate"] for r in rows) / len(rows), 4),
            "per_case": {
                r["case_id"]: {
                    "r0_nm": r["r0_epe_nm"],
                    "final_nm": r["final_best_epe_nm"],
                    "gain_nm": r["total_gain_nm"],
                    "fail_rate": r["fail_rate"],
                }
                for r in rows
            },
        }

    report_path = out_dir / args.report_name
    report_path.write_text(json.dumps(summary_table, indent=2), encoding="utf-8")
    print("\n=== FINAL UNSEEN very_dense SHOWDOWN REPORT ===", flush=True)
    print(json.dumps(summary_table, indent=2), flush=True)


if __name__ == "__main__":
    main()
