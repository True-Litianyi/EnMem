"""Long-Horizon (40-Round) Real-Calibre Showdown: EnMem V4 vs 78-feat GBDT vs Actor Only.

Runs on the 4 locked unseen `very_dense` layouts (metal_09, metal_10, poly_09, poly_10)
with matched LLM Actor proposals, resumable per-trial checkpoints, and milestone logs
at rounds t = 12, 20, 30, 40 (480 full-window Calibre runs total across 3 arms).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    load_cases_catalog,
    query_enmem_scorer,
)
from enmem.litho_vpe.serializer import (  # noqa: E402
    extract_knobs_from_svrf,
    serialize_transition,
    unified_svrf_diff as unified_diff,
)
UNSEEN_CASES = ["metal_09", "metal_10", "poly_09", "poly_10"]

MILESTONES = [12, 20, 30, 40]


def compute_milestones(r0_epe: float, traj: List[dict]) -> dict:
    """Compute best MaxEPE, gain, and cumulative failure rate at each milestone round."""
    out: Dict[str, dict] = {}
    for m in MILESTONES:
        sub = [r for r in traj if int(r["trial"]) <= m]
        if len(sub) < m:
            continue
        best_m = min([r0_epe] + [float(r["best_epe_nm"]) for r in sub if r.get("best_epe_nm") is not None])
        fails_m = sum(1 for r in sub if not r.get("feasible", False))
        out[str(m)] = {
            "best_epe_nm": round(best_m, 3),
            "gain_nm": round(r0_epe - best_m, 3),
            "fail_rate": round(fails_m / float(m), 4),
            "n_fail": fails_m,
        }
    return out


def run_one_arm_case(task: dict) -> dict:
    """Execute or resume a single (arm, unseen-layout) closed-loop trajectory."""
    from litho_arena import eval_calibre_job, sha256_text, summarize_hotspots  # noqa: E402
    from run_unseen_showdown import propose_8_actor_candidates  # noqa: E402

    arm = task["arm"]
    case_info = task["case_info"]
    cid = case_info["case_id"]
    n_trials = int(task["n_trials"])
    scorer_url = task["scorer_url"]
    score_key = task["score_key"]
    llm_url = task["llm_url"]
    llm_model = task["llm_model"]
    out_dir = Path(task["out_dir"]) / arm / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "summary.json"
    state_file = out_dir / "state.json"
    best_svrf_file = out_dir / "best.svrf"

    if result_file.exists():
        existing = json.loads(result_file.read_text(encoding="utf-8"))
        if int(existing.get("n_trials", 0)) >= n_trials:
            return existing

    r0_deck = Path(case_info["r0_svrf"]).read_text(encoding="utf-8")
    r0_metrics = case_info["r0_metrics"]
    r0_epe = float(r0_metrics["edge_normal_max_epe_nm"])

    if state_file.exists():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        cur_deck = best_svrf_file.read_text(encoding="utf-8") if best_svrf_file.exists() else r0_deck
        cur_metrics = st["cur_metrics"]
        cur_hotspots = st["cur_hotspots"]
        best_epe = float(st["best_epe"])
        seen_shas = set(st["seen_shas"])
        history = list(st["history"])
        traj = list(st["traj"])
        n_fail = int(st["n_fail"])
        prev_wall = float(st.get("wall_s", 0.0))
        start_t = len(traj) + 1
    else:
        cur_deck = r0_deck
        cur_metrics = copy.deepcopy(r0_metrics)
        cur_hotspots = case_info["r0_hotspots"]
        best_epe = r0_epe
        seen_shas = {sha256_text(r0_deck)}
        history = []
        traj = []
        n_fail = 0
        prev_wall = 0.0
        start_t = 1
        best_svrf_file.write_text(cur_deck, encoding="utf-8")

    t_arm0 = time.perf_counter()
    rule = "ev" if score_key == "ev_score" else "linear"

    for t in range(start_t, n_trials + 1):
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
            traj.append(
                {
                    "trial": t,
                    "status": "no_legal_proposal",
                    "feasible": False,
                    "retained": False,
                    "best_epe_nm": round(best_epe, 3),
                }
            )
        else:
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
                scores = query_enmem_scorer(scorer_url, texts, decision_rule=rule)
                pick_idx = max(range(len(scores)), key=lambda i: scores[i].get(score_key, scores[i]["utility"]))
                pick_score = scores[pick_idx]

            chosen_deck, chosen_rat = cands[pick_idx]
            seen_shas.add(sha256_text(chosen_deck))

            job = {
                "worker_tag": f"sd40_{arm}_{cid}_t{t}",
                "work_dir": str(out_dir / f"work_t{t}"),
                "layout_gds": case_info["full_gds"],
                "gauges_json": case_info["full_gauges"],
                "target_layer": case_info["target_layer"],
                "r0_metrics": r0_metrics,
                "child_deck": chosen_deck,
            }
            res = eval_calibre_job(job)
            after_m = res["metrics"]
            after_epe = (
                float(after_m["edge_normal_max_epe_nm"]) if after_m.get("edge_normal_max_epe_nm") is not None else None
            )
            feasible = bool(res["feasible"] and res["measurement_valid"])
            retained = False
            if not feasible:
                n_fail += 1
                history.append(f"Trial {t} FAILED ({','.join(res['reasons'][:2])}): {chosen_rat[:70]}")
            elif after_epe is not None and after_epe < best_epe - 0.01:
                gain = best_epe - after_epe
                best_epe = after_epe
                cur_deck = chosen_deck
                cur_metrics = after_m
                cur_hotspots = res["hotspots"]
                retained = True
                best_svrf_file.write_text(cur_deck, encoding="utf-8")
                history.append(f"Trial {t} IMPROVED -{gain:.2f}nm -> {best_epe:.2f}nm: {chosen_rat[:70]}")
            else:
                after_val = after_epe if after_epe is not None else -1.0
                history.append(
                    f"Trial {t} NO_GAIN (after={after_val:.2f}nm vs best={best_epe:.2f}nm): {chosen_rat[:70]}"
                )

            traj.append(
                {
                    "trial": t,
                    "n_cands": len(cands),
                    "pick_idx": pick_idx,
                    "score": pick_score,
                    "feasible": feasible,
                    "retained": retained,
                    "after_epe_nm": round(after_epe, 3) if after_epe is not None else None,
                    "best_epe_nm": round(best_epe, 3),
                    "reasons": res["reasons"],
                    "wall_s": res["wall_s"],
                }
            )
            after_str = f"{after_epe:.2f}nm" if after_epe is not None else "FAIL"
            print(
                f"  [{arm} | {cid:<8s}] t{t:02d}/{n_trials:02d} | pick={pick_idx}/{len(cands)} | "
                f"after={after_str} | best={best_epe:.2f}nm (gain={r0_epe - best_epe:.2f}nm) | "
                f"feas={feasible} | {res['wall_s']:.1f}s",
                flush=True,
            )

        state_file.write_text(
            json.dumps(
                {
                    "arm": arm,
                    "case_id": cid,
                    "best_epe": best_epe,
                    "cur_metrics": cur_metrics,
                    "cur_hotspots": cur_hotspots,
                    "seen_shas": sorted(seen_shas),
                    "history": history,
                    "traj": traj,
                    "n_fail": n_fail,
                    "wall_s": round(prev_wall + (time.perf_counter() - t_arm0), 1),
                }
            ),
            encoding="utf-8",
        )

    summary = {
        "arm": arm,
        "case_id": cid,
        "r0_epe_nm": round(r0_epe, 3),
        "final_best_epe_nm": round(best_epe, 3),
        "total_gain_nm": round(r0_epe - best_epe, 3),
        "fail_rate": round(n_fail / max(1, n_trials), 4),
        "n_trials": n_trials,
        "n_fail": n_fail,
        "wall_s": round(prev_wall + (time.perf_counter() - t_arm0), 1),
        "milestones": compute_milestones(r0_epe, traj),
        "trajectory": traj,
    }
    result_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 40-round matched Calibre closed-loop showdown.")
    ap.add_argument("--arms", nargs="+", default=["enmem_v4_ev", "gbdt_ev", "baseline"])
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--out_dir", default="./arena_work/unseen_showdown_40r")
    ap.add_argument("--llm_url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm_model", default=os.environ.get("OPENAI_MODEL", "your-llm-model"))
    ap.add_argument("--enmem_url", default="http://127.0.0.1:8790")
    ap.add_argument("--gbdt_url", default="http://127.0.0.1:8796")
    ap.add_argument("--report_name", default="showdown_40r_report.json")
    args = ap.parse_args()

    from run_unseen_showdown import prepare_unseen_r0  # noqa: E402

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = [c for c in load_cases_catalog() if c["case_id"] in UNSEEN_CASES]
    assert len(metas) == 4, f"Expected 4 unseen layouts, found {len(metas)}"

    case_infos = {m["case_id"]: prepare_unseen_r0(m, out_dir) for m in metas}
    url_map = {"enmem_v4_ev": args.enmem_url, "gbdt_ev": args.gbdt_url, "baseline": ""}
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for arm in args.arms:
        if url_map.get(arm):
            with no_proxy.open(url_map[arm].rstrip("/") + "/health", timeout=15) as resp:
                h = json.loads(resp.read().decode("utf-8"))
            print(f"  HEALTH [{arm}] -> {url_map[arm]}: tag={h.get('tag')} ok={h.get('ok')}", flush=True)

    report_path = DEFAULT_RESULTS_DIR / args.report_name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_table: Dict[str, dict] = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    )

    for arm in args.arms:
        skey = "ev_score" if arm.endswith("_ev") else "utility"
        tasks = [
            {
                "arm": arm,
                "case_info": case_infos[cid],
                "n_trials": args.n_trials,
                "scorer_url": url_map.get(arm, ""),
                "score_key": skey,
                "llm_url": args.llm_url,
                "llm_model": args.llm_model,
                "out_dir": str(out_dir),
            }
            for cid in UNSEEN_CASES
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            arm_res = list(pool.map(run_one_arm_case, tasks))

        ms_agg = {}
        for m in MILESTONES:
            mk = str(m)
            if all(mk in r["milestones"] for r in arm_res):
                ms_agg[mk] = {
                    "mean_best_epe_nm": round(sum(r["milestones"][mk]["best_epe_nm"] for r in arm_res) / len(arm_res), 3),
                    "mean_gain_nm": round(sum(r["milestones"][mk]["gain_nm"] for r in arm_res) / len(arm_res), 3),
                    "mean_fail_rate": round(sum(r["milestones"][mk]["fail_rate"] for r in arm_res) / len(arm_res), 4),
                }

        summary_table[arm] = {
            "mean_r0_epe_nm": round(sum(r["r0_epe_nm"] for r in arm_res) / len(arm_res), 3),
            "mean_final_epe_nm": round(sum(r["final_best_epe_nm"] for r in arm_res) / len(arm_res), 3),
            "mean_gain_nm": round(sum(r["total_gain_nm"] for r in arm_res) / len(arm_res), 3),
            "mean_fail_rate": round(sum(r["fail_rate"] for r in arm_res) / len(arm_res), 4),
            "mean_wall_s": round(sum(r["wall_s"] for r in arm_res) / len(arm_res), 1),
            "milestones": ms_agg,
            "per_case": {
                r["case_id"]: {
                    "r0_nm": r["r0_epe_nm"],
                    "final_nm": r["final_best_epe_nm"],
                    "gain_nm": r["total_gain_nm"],
                    "fail_rate": r["fail_rate"],
                    "wall_s": r["wall_s"],
                    "milestones": r["milestones"],
                }
                for r in arm_res
            },
        }
        report_path.write_text(json.dumps(summary_table, indent=2), encoding="utf-8")
        print(f"Saved 40-round report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
