"""Litho-Arena: 7-Way Parallel Physical OPC Self-Play & Contrastive Data Engine.

Combines:
1. 32 verified ±2.0um optical-halo physical clips across 16 TRAINING layouts (zero unseen leakage)
2. OpenAI-compatible LLM Actor configured via `--llm_url` / `OPENAI_BASE_URL`
3. TuRBO-style Local Trust-Region Bayesian Optimization over legal SVRF knobs
4. EnMem-VPE-435M guided exploitation + active uncertainty boundary probing
5. 7-way parallel real Calibre OPC+Litho+MRC evaluation -> clean size-7 GRPO groups!
6. Periodic full-window verification + Elite Recipe Bank for deep-EPE (<8nm) exploration
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import (  # noqa: E402
    call_openai_chat,
    ensure_vpevolve,
    load_or_build_request,
    query_enmem_scorer,
)
from enmem.litho_vpe.serializer import (  # noqa: E402
    compute_composite_reward,
    extract_knobs_from_svrf,
    serialize_transition,
    unified_svrf_diff as unified_diff,
)

REPO = ensure_vpevolve()
from vpevolve.environment import objective, physical  # noqa: E402
from vpevolve.environment.kernels.operations import apply_operations, catalog  # noqa: E402

LOCKED_UNSEEN = {"metal_09", "metal_10", "poly_09", "poly_10"}
QUALITY_RATIO = 1.05


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def summarize_hotspots(hotspots: List[dict]) -> str:
    parts = []
    for i, h in enumerate((hotspots or [])[:4], start=1):
        val = h.get("signed_epe_nm")
        if val is None:
            val = h.get("magnitude_epe_nm")
        if val is not None:
            parts.append("hs%d:%+.1fnm" % (i, float(val)))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Numeric & Categorical SVRF Knob Space (100% Legal via operations.apply_operations)
# ---------------------------------------------------------------------------
NUMERIC_KNOB_SPECS = [
    # (scope_substr, cmd, lo, hi, decimals)
    ("denseopc_options", "max_opc_move", 0.025, 0.140, 3),
    ("denseopc_options", "max_iter_movement", 0.002, 0.020, 4),
    ("denseopc_options", "jog_freeze", 0.003, 0.022, 4),
    ("denseopc_options", "jog_ignore_metric", 0.002, 0.018, 4),
    ("denseopc_options", "fragment_min", 0.012, 0.042, 4),
    ("sraf_options", "minwidth", 0.022, 0.042, 4),
    ("sraf_options", "maxwidth", 0.028, 0.055, 4),
    ("sraf_options", "maxlength", 0.060, 0.220, 4),
    ("sraf_options", "extension", 0.005, 0.045, 4),
    ("sraf_options", "minlength", 0.045, 0.140, 4),
    ("sraf_options", "minsquarelength", 0.030, 0.075, 4),
    ("sraf_options", "minoffset", 0.035, 0.110, 4),
    ("sraf_options", "maxoffset", 0.160, 0.450, 3),
    ("sraf_options", "minfeaturespace", 0.035, 0.095, 4),
    ("fragment_layer", "fragment_min", 0.012, 0.038, 4),
    ("fragment_layer", "fragment_max", 0.035, 0.130, 4),
]


def parse_deck_vector(deck: str) -> Tuple[np.ndarray, List[dict]]:
    """Extract normalized [0, 1] knob vector + editable catalog."""
    cat = catalog(deck)
    vec = []
    for scope_sub, cmd, lo, hi, _ in NUMERIC_KNOB_SPECS:
        val = 0.5 * (lo + hi)
        for row in cat:
            if scope_sub in row["scope"] and row["command"] == cmd:
                if scope_sub == "denseopc_options" and "fragment_layer" in row["scope"]:
                    continue
                parts = row["line"].split()
                if len(parts) >= 2:
                    try:
                        val = float(parts[1])
                    except ValueError:
                        pass
                break
        norm = max(0.0, min(1.0, (val - lo) / max(1e-9, hi - lo)))
        vec.append(norm)
    # Also encode mean feedback magnitude & fragment_max value
    fb_mag = 0.47
    fmax_val = 0.060
    for row in cat:
        if row["command"] == "feedback":
            nums = []
            for tok in row["line"].split()[1:]:
                try:
                    nums.append(abs(float(tok)))
                except ValueError:
                    pass
            if nums:
                fb_mag = float(np.mean(nums))
        elif row["command"] == "fragment_max" and "fragment_layer" not in row["scope"]:
            parts = row["line"].split()
            if len(parts) >= 2:
                try:
                    fmax_val = float(parts[1])
                except ValueError:
                    pass
    vec.append(max(0.0, min(1.0, (fb_mag - 0.15) / 0.70)))
    vec.append(max(0.0, min(1.0, (fmax_val - 0.025) / 0.095)))
    return np.array(vec, dtype=np.float64), cat


def _find_row(cat: List[dict], scope_sub: str, cmd: str, exclude_scope: str = "") -> Optional[dict]:
    for row in cat:
        if scope_sub in row["scope"] and row["command"] == cmd:
            if exclude_scope and exclude_scope in row["scope"]:
                continue
            return row
    return None


def propose_turbo_bo_candidates(
    parent_deck: str,
    obs_vecs: List[np.ndarray],
    obs_rewards: List[float],
    tr_radius: float,
    rng: random.Random,
    n_out: int = 14,
) -> List[Tuple[str, str, str]]:
    """TuRBO-inspired local trust-region BO proposer over legal SVRF knobs.

    Returns list of (child_deck, source_tag, rationale).
    """
    base_vec, cat = parse_deck_vector(parent_deck)
    dim = len(base_vec)

    # Fit fast RBF Kernel Ridge Surrogate + posterior std if we have >= 4 observations
    use_gp = len(obs_vecs) >= 4
    if use_gp:
        X = np.vstack(obs_vecs)
        y = np.array(obs_rewards, dtype=np.float64)
        y_mean = float(y.mean())
        y_std = float(y.std()) + 1e-3
        y_norm = (y - y_mean) / y_std
        ls = 0.35
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
        K = np.exp(-0.5 * d2 / (ls * ls)) + 0.08 * np.eye(len(X))
        try:
            K_inv = np.linalg.inv(K)
            alpha = K_inv @ y_norm
        except np.linalg.LinAlgError:
            use_gp = False

    def _mutate_ops(radius: float, force_bold: bool = False) -> Tuple[List[dict], np.ndarray, str]:
        ops_by_target: Dict[str, dict] = {}
        new_vec = base_vec.copy()
        notes = []

        # Pick 1 to 4 knob families to mutate jointly
        n_knobs = rng.choice([1, 2, 2, 3, 4]) if not force_bold else rng.choice([2, 3, 4])
        choices = [
            "num_opc",
            "num_sraf",
            "feedback",
            "fragment_max",
            "opc_iter",
            "line_end",
            "frag_corner",
            "sraf_avoid",
        ]
        # Bias toward high-impact OPC levers (movement, feedback, fragmentation, iterations) + SRAF
        weights = [0.34, 0.10, 0.24, 0.16, 0.08, 0.04, 0.02, 0.02]
        picked = set(rng.choices(choices, weights=weights, k=n_knobs))

        for ch in picked:
            if ch == "num_opc":
                idx = rng.choice([0, 1, 2, 3, 4])
                scope_sub, cmd, lo, hi, dec = NUMERIC_KNOB_SPECS[idx]
                row = _find_row(cat, scope_sub, cmd, exclude_scope="fragment_layer")
                if row:
                    step = rng.uniform(-radius, radius) * (1.8 if force_bold else 1.0)
                    nv = max(0.0, min(1.0, float(base_vec[idx]) + step))
                    val = lo + nv * (hi - lo)
                    new_vec[idx] = nv
                    ops_by_target[row["id"]] = {
                        "target": row["id"],
                        "action": "replace",
                        "lines": [("%s %." + str(dec) + "f") % (cmd, val)],
                    }
                    notes.append("%s=%.4f" % (cmd, val))
            elif ch == "num_sraf":
                idx = rng.randint(5, len(NUMERIC_KNOB_SPECS) - 1)
                scope_sub, cmd, lo, hi, dec = NUMERIC_KNOB_SPECS[idx]
                row = _find_row(cat, scope_sub, cmd)
                if row:
                    step = rng.uniform(-radius, radius) * (1.6 if force_bold else 1.0)
                    nv = max(0.0, min(1.0, float(base_vec[idx]) + step))
                    val = lo + nv * (hi - lo)
                    new_vec[idx] = nv
                    ops_by_target[row["id"]] = {
                        "target": row["id"],
                        "action": "replace",
                        "lines": [("%s %." + str(dec) + "f") % (cmd, val)],
                    }
                    notes.append("sraf.%s=%.4f" % (cmd, val))
            elif ch == "feedback":
                row = _find_row(cat, "denseopc_options", "feedback")
                if row:
                    cur_vals = []
                    for tok in row["line"].split()[1:]:
                        try:
                            cur_vals.append(float(tok))
                        except ValueError:
                            pass
                    if not cur_vals:
                        cur_vals = [-0.3, -0.4, -0.5, -0.6, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2]
                    mode = rng.choice(["scale", "front_boost", "tail_damp", "aggressive", "smooth"])
                    if mode == "scale":
                        sc = 1.0 + rng.uniform(-0.45 * radius * 2.0, 0.55 * radius * 2.0)
                        nv_list = [max(-0.95, min(-0.08, v * sc)) for v in cur_vals]
                    elif mode == "front_boost":
                        nv_list = [
                            max(-0.95, min(-0.10, v * (1.25 if i < 5 else 0.90)))
                            for i, v in enumerate(cur_vals)
                        ]
                    elif mode == "tail_damp":
                        nv_list = [
                            max(-0.95, min(-0.05, v * (1.05 if i < 5 else 0.72)))
                            for i, v in enumerate(cur_vals)
                        ]
                    elif mode == "aggressive":
                        nv_list = [max(-0.95, min(-0.15, v - rng.uniform(0.08, 0.25))) for v in cur_vals]
                    else:
                        nv_list = [max(-0.85, min(-0.08, v * rng.uniform(0.65, 0.88))) for v in cur_vals]
                    new_vec[dim - 2] = max(0.0, min(1.0, (float(np.mean(np.abs(nv_list))) - 0.15) / 0.70))
                    ops_by_target[row["id"]] = {
                        "target": row["id"],
                        "action": "replace",
                        "lines": ["feedback " + " ".join("%.2f" % x for x in nv_list)],
                    }
                    notes.append("feedback(%s)" % mode)
            elif ch == "fragment_max":
                row = _find_row(cat, "denseopc_options", "fragment_max", exclude_scope="fragment_layer")
                if row:
                    fmax = max(0.025, min(0.110, 0.025 + (float(base_vec[dim - 1]) + rng.uniform(-radius, radius)) * 0.095))
                    mlen = max(fmax * 1.5, min(0.280, rng.uniform(0.080, 0.240)))
                    new_vec[dim - 1] = max(0.0, min(1.0, (fmax - 0.025) / 0.095))
                    ops_by_target[row["id"]] = {
                        "target": row["id"],
                        "action": "replace",
                        "lines": ["fragment_max %.3f -minlen %.3f" % (fmax, mlen)],
                    }
                    notes.append("frag_max=%.3f/%.3f" % (fmax, mlen))
            elif ch == "opc_iter":
                iter_rows = [r for r in cat if r["command"] == "OPC_ITERATION"]
                if iter_rows:
                    r_pick = rng.choice([iter_rows[0], iter_rows[-1]])
                    cur_i = int(r_pick["line"].split()[1])
                    new_i = max(1, min(10, cur_i + rng.choice([-2, -1, 1, 2, 3])))
                    ops_by_target[r_pick["id"]] = {
                        "target": r_pick["id"],
                        "action": "replace",
                        "lines": ["OPC_ITERATION %d" % new_i],
                    }
                    notes.append("iter=%d" % new_i)
            elif ch == "line_end":
                row = _find_row(cat, "denseopc_options", "line_end_fragment")
                if row:
                    nv_s = "on" if "off" in row["line"] else "off"
                    ops_by_target[row["id"]] = {
                        "target": row["id"],
                        "action": "replace",
                        "lines": ["line_end_fragment " + nv_s],
                    }
                    notes.append("le_frag=" + nv_s)
            elif ch == "frag_corner":
                c_rows = [r for r in cat if r["command"] == "fragment_corner"]
                if len(c_rows) >= 2:
                    r2 = c_rows[1]
                    preset = rng.choice(
                        [
                            "fragment_corner convex convex length >= 0.100 fragment 0.040 0.030 0.025 0.020",
                            "fragment_corner convex convex length >= 0.080 fragment 0.035 0.025 0.020 0.015",
                            "fragment_corner convex convex length >= 0.100 fragment 0.050 0.040 0.030 0.025",
                            "fragment_corner convex convex length >= 0.120 fragment 0.060 0.045 0.035 0.030",
                        ]
                    )
                    ops_by_target[r2["id"]] = {"target": r2["id"], "action": "replace", "lines": [preset]}
                    notes.append("frag_corner")
            elif ch == "sraf_avoid":
                a_rows = [r for r in cat if r["command"] == "sraf_print_avoidance"]
                if a_rows:
                    st = rng.choice([0.0005, 0.001, 0.002, 0.003, 0.005])
                    for ar in a_rows:
                        ops_by_target[ar["id"]] = {
                            "target": ar["id"],
                            "action": "replace",
                            "lines": ["sraf_print_avoidance -layer METAL_SRAF_INITIAL -step %.4f" % st],
                        }
                    notes.append("sraf_step=%.4f" % st)

        return list(ops_by_target.values()), new_vec, ",".join(notes)

    pool_cands = []
    seen_shas = {sha256_text(parent_deck)}
    for k in range(n_out * 5):
        bold = (k % 5 == 0)
        ops, vec, note = _mutate_ops(tr_radius, force_bold=bold)
        if not ops:
            continue
        try:
            child = apply_operations(parent_deck, ops)
        except Exception:
            continue
        h = sha256_text(child)
        if h in seen_shas:
            continue
        seen_shas.add(h)
        # Score via GP Thompson / UCB acquisition if available
        if use_gp:
            d2_c = ((X - vec[None, :]) ** 2).sum(axis=-1)
            k_vec = np.exp(-0.5 * d2_c / (ls * ls))
            mu = float(k_vec @ alpha)
            var = max(1e-4, 1.0 - float(k_vec @ K_inv @ k_vec))
            acq = mu + rng.uniform(0.3, 1.5) * math.sqrt(var)
        else:
            acq = rng.random()
        pool_cands.append((acq, child, "turbo_bold" if bold else "turbo_bo", note))
        if len(pool_cands) >= n_out * 3:
            break

    pool_cands.sort(key=lambda x: x[0], reverse=True)
    # Keep mix of top GP-UCB and random bold probes for contrast
    selected = pool_cands[: max(1, n_out - 3)]
    rem = pool_cands[max(1, n_out - 3) :]
    rng.shuffle(rem)
    selected.extend(rem[:3])
    return [(c[1], c[2], c[3]) for c in selected[:n_out]]


# ---------------------------------------------------------------------------
# OpenAI-Compatible LLM Actor Proposer
# ---------------------------------------------------------------------------
def propose_llm_actor_candidates(
    parent_deck: str,
    domain: str,
    pattern_family: str,
    cur_metrics: dict,
    hotspots: List[dict],
    recent_history: List[str],
    llm_url: str,
    llm_model: str,
    n_proposals: int = 5,
) -> List[Tuple[str, str, str]]:
    cat = catalog(parent_deck)
    cat_text = "\n".join("  id=%s | %s | %s" % (r["id"], r["scope"], r["line"]) for r in cat)
    hs_text = summarize_hotspots(hotspots)
    hist_text = "\n".join(recent_history[-5:]) if recent_history else "(start from R0)"

    prompt = (
        "You are an expert semiconductor OPC lithography engineer optimizing a Calibre SVRF recipe.\n"
        "Domain: %s | Density family: %s\n"
        "Current metrics: max_epe=%.2fnm, mean_epe=%.3fnm, p95=%.2fnm, pvb=%.5fum, mrc=%s, sraf_err=%s\n"
        "Top hotspots: %s\n"
        "Recent trial outcomes:\n%s\n\n"
        "Editable SVRF catalog (ONLY use these exact target ids, action='replace'):\n%s\n\n"
        "Propose %d DIVERSE candidate SVRF edits to minimize max_epe while keeping mrc=0, sraf_err=0, "
        "and mean_epe/pvb within 1.05x of R0. Include both conservative refinements and stronger multi-knob ideas.\n"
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
        n_proposals,
    )

    try:
        data = call_openai_chat(
            llm_url,
            llm_model,
            [{"role": "user", "content": prompt}],
            temperature=0.75,
            max_tokens=1400,
            timeout=45,
        )
        content = data["choices"][0]["message"]["content"]
        # Extract JSON block cleanly
        m = re.search(r"\{.*\}", content, flags=re.S)
        if not m:
            return []
        parsed = json.loads(m.group(0))
        out = []
        seen = {sha256_text(parent_deck)}
        for item in parsed.get("candidates") or []:
            ops = item.get("operations") or []
            if not ops:
                continue
            try:
                child = apply_operations(parent_deck, ops)
            except Exception:
                continue
            h = sha256_text(child)
            if h in seen:
                continue
            seen.add(h)
            out.append((child, "llm_actor", str(item.get("rationale") or "")[:120]))
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# EnMem-VPE Scorer Client
# ---------------------------------------------------------------------------
def query_scorer_safe(scorer_url: str, texts: List[str], decision_rule: str = "ev") -> List[dict]:
    if not scorer_url or not texts:
        return [
            {"p_fail": 0.2, "p_imp": 0.2, "pred_delta_nm": 0.0, "rank_score": 0.0, "utility": 0.0, "uncertainty": 0.5}
            for _ in texts
        ]
    try:
        return query_enmem_scorer(scorer_url, texts, decision_rule=decision_rule)
    except Exception:
        return [
            {"p_fail": 0.2, "p_imp": 0.2, "pred_delta_nm": 0.0, "rank_score": 0.0, "utility": 0.0, "uncertainty": 0.5}
            for _ in texts
        ]


# ---------------------------------------------------------------------------
# Real Calibre Parallel Worker (Clip or Full Window)
# ---------------------------------------------------------------------------
def eval_calibre_job(job: dict) -> dict:
    """Execute one real Calibre OPC+Litho+MRC evaluation and immediately clean heavy scratch files."""
    work = Path(job["work_dir"]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("./tmp/enmem_arena_%s_%d" % (job["worker_tag"], os.getpid()))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    recipe_path = work / "candidate.svrf"
    recipe_path.write_text(job["child_deck"], encoding="utf-8")

    req = load_or_build_request(
        target_gds=Path(job["layout_gds"]),
        gauges_json=Path(job["gauges_json"]),
        recipe_path=recipe_path,
        target_layer=int(job["target_layer"]),
        work_dir=work,
        tmpdir=tmp_dir,
        max_concurrent_jobs=int(job.get("max_concurrent_jobs", 8)),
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
        assess = objective.assess(resp, job["r0_metrics"], QUALITY_RATIO)
        out = {
            "ok": True,
            "wall_s": round(dt, 2),
            "measurement_valid": bool(resp.get("measurement_valid", False)),
            "hard_feasible": bool(resp.get("hard_feasible", False)),
            "feasible": bool(assess["feasible"]),
            "reasons": assess["reasons"],
            "metrics": resp.get("metrics") or {},
            "hotspots": (resp.get("hotspots") or [])[:5],
        }
    except Exception as exc:
        out = {
            "ok": False,
            "wall_s": round(time.perf_counter() - t0, 2),
            "measurement_valid": False,
            "hard_feasible": False,
            "feasible": False,
            "reasons": ["calibre_exception:" + str(exc)[:120]],
            "metrics": {},
            "hotspots": [],
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


# ---------------------------------------------------------------------------
# Main Arena Collector Loop
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="./arena_work/clips/arena_clips_manifest.json")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--elite_bank", default="./arena_work/elite_bank.json")
    ap.add_argument("--round_tag", default="V1")
    ap.add_argument("--target_trials", type=int, default=2000)
    ap.add_argument("--steps_per_episode", type=int, default=12)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--scorer_url", default="http://127.0.0.1:8790")
    ap.add_argument("--llm_url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm_model", default=os.environ.get("OPENAI_MODEL", "your-openai-compatible-model"))
    ap.add_argument("--elite_resume_prob", type=float, default=0.20)
    ap.add_argument("--full_window_ep_prob", type=float, default=0.25)
    ap.add_argument("--max_stall_steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    clips = manifest["clips"]
    for c in clips:
        assert c["case_id"] not in LOCKED_UNSEEN, "LEAKAGE BLOCKED: " + c["case_id"]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_count = 0
    if out_path.exists():
        existing_count = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())

    elite_path = Path(args.elite_bank)
    elite_bank: Dict[str, dict] = json.loads(elite_path.read_text(encoding="utf-8")) if elite_path.exists() else {}

    t_start = time.perf_counter()
    collected = existing_count
    ep_idx = 0

    print(
        "[ARENA %s] Starting: existing=%d target=%d clips=%d workers=%d scorer=%s"
        % (args.round_tag, existing_count, args.target_trials, len(clips), args.workers, args.scorer_url),
        flush=True,
    )

    clip_order = list(clips)
    rng.shuffle(clip_order)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while collected < args.target_trials:
            clip = clip_order[ep_idx % len(clip_order)]
            ep_idx += 1
            if ep_idx % len(clip_order) == 0:
                rng.shuffle(clip_order)

            cid = clip["case_id"]
            clip_id = clip["clip_id"]
            r0_deck = Path(clip["r0_svrf"]).read_text(encoding="utf-8")

            # Mix 75% fast ±2.0um clip episodes + 25% exact 7-way full-window GRPO episodes!
            use_full_ep = (rng.random() < args.full_window_ep_prob)
            ep_stage = "full_window" if use_full_ep else "clip_5x5"
            ep_layout = clip["full_gds"] if use_full_ep else clip["clip_gds"]
            ep_gauges = clip["full_gauges"] if use_full_ep else clip["clip_gauges"]
            r0_metrics = clip["full_r0_metrics"] if use_full_ep else clip["clip_r0_metrics"]
            ep_steps = min(args.steps_per_episode, 6) if use_full_ep else args.steps_per_episode

            # Only resume from mid-water elite recipes (6.0..15.0nm), avoiding saturated <5nm floor plateaus!
            eb = elite_bank.get(clip_id)
            eb_epe = float(eb.get("best_epe", 99.0)) if eb else 99.0
            if (not use_full_ep) and eb and (6.0 <= eb_epe <= 15.0) and rng.random() < args.elite_resume_prob:
                cur_deck = eb["deck"]
                cur_metrics = eb["metrics"]
                cur_hotspots = eb.get("hotspots") or clip["clip_r0_hotspots"]
                start_mode = "elite_mid(%.2fnm)" % eb_epe
            else:
                cur_deck = r0_deck
                cur_metrics = copy.deepcopy(r0_metrics)
                cur_hotspots = clip["clip_r0_hotspots"]
                start_mode = "R0_%s(%.2fnm)" % (ep_stage, float(r0_metrics.get("edge_normal_max_epe_nm") or 0.0))

            start_epe = float(cur_metrics.get("edge_normal_max_epe_nm") or 99.0)
            best_epe = start_epe
            best_deck = cur_deck
            best_metrics = cur_metrics
            best_hotspots = cur_hotspots

            obs_vecs: List[np.ndarray] = []
            obs_rewards: List[float] = []
            recent_hist: List[str] = []
            seen_ep_shas = {sha256_text(cur_deck)}
            tr_radius = 0.35
            no_imp_streak = 0
            total_stall_streak = 0
            imp_streak = 0

            print(
                "\n[ARENA %s] Ep %d | %s (%s/%s/%s) | start=%s | collected=%d/%d"
                % (args.round_tag, ep_idx, clip_id, clip["domain"], clip["pattern_family"], ep_stage, start_mode, collected, args.target_trials),
                flush=True,
            )

            for step in range(1, ep_steps + 1):
                if collected >= args.target_trials:
                    break
                step_t0 = time.perf_counter()
                parent_sha = sha256_text(cur_deck)
                parent_knobs = extract_knobs_from_svrf(cur_deck)
                hs_sum = summarize_hotspots(cur_hotspots)

                # 1. Hybrid Candidate Generation Pool (100B LLM Actor + TuRBO-BO)
                llm_cands = propose_llm_actor_candidates(
                    cur_deck,
                    clip["domain"],
                    clip["pattern_family"],
                    cur_metrics,
                    cur_hotspots,
                    recent_hist,
                    args.llm_url,
                    args.llm_model,
                    n_proposals=5,
                )
                bo_cands = propose_turbo_bo_candidates(
                    cur_deck,
                    obs_vecs,
                    obs_rewards,
                    tr_radius,
                    rng,
                    n_out=16,
                )

                # Merge unique unseen candidates
                raw_pool = []
                local_seen = set(seen_ep_shas)
                for deck_c, src_c, rat_c in llm_cands + bo_cands:
                    h_c = sha256_text(deck_c)
                    if h_c in local_seen:
                        continue
                    local_seen.add(h_c)
                    diff_c = unified_diff(cur_deck, deck_c)
                    text_c = serialize_transition(
                        domain=clip["domain"],
                        pattern_family=clip["pattern_family"],
                        stage=ep_stage,
                        before_metrics=cur_metrics,
                        parent_knobs=parent_knobs,
                        raw_diff=diff_c,
                        hotspots_summary=hs_sum,
                        local_rules_count=0,
                    )
                    raw_pool.append(
                        {
                            "child_deck": deck_c,
                            "child_sha": h_c,
                            "source": src_c,
                            "rationale": rat_c,
                            "diff": diff_c,
                            "text": text_c,
                        }
                    )
                if len(raw_pool) < args.workers:
                    # Fallback wider radius BO fill
                    extra = propose_turbo_bo_candidates(cur_deck, obs_vecs, obs_rewards, 0.65, rng, n_out=14)
                    for deck_c, src_c, rat_c in extra:
                        h_c = sha256_text(deck_c)
                        if h_c in local_seen:
                            continue
                        local_seen.add(h_c)
                        diff_c = unified_diff(cur_deck, deck_c)
                        text_c = serialize_transition(
                            domain=clip["domain"],
                            pattern_family=clip["pattern_family"],
                            stage=ep_stage,
                            before_metrics=cur_metrics,
                            parent_knobs=parent_knobs,
                            raw_diff=diff_c,
                            hotspots_summary=hs_sum,
                            local_rules_count=0,
                        )
                        raw_pool.append(
                            {
                                "child_deck": deck_c,
                                "child_sha": h_c,
                                "source": src_c,
                                "rationale": rat_c,
                                "diff": diff_c,
                                "text": text_c,
                            }
                        )
                if not raw_pool:
                    break

                # 2. Score pool with current EnMem-VPE-435M (<25ms)
                scores = query_scorer_safe(args.scorer_url, [c["text"] for c in raw_pool])
                for c, sc in zip(raw_pool, scores):
                    c["vpe_score"] = sc

                # 3. Select GRPO-Optimal Diverse Batch of G=7
                chosen: List[dict] = []
                chosen_shas = set()

                def _pick(sorted_items: List[dict], k: int, tag: str) -> None:
                    if k <= 0 or len(chosen) >= args.workers:
                        return
                    cnt = 0
                    for it in sorted_items:
                        if len(chosen) >= args.workers or cnt >= k:
                            break
                        if it["child_sha"] in chosen_shas:
                            continue
                        it["pick_role"] = tag
                        chosen.append(it)
                        chosen_shas.add(it["child_sha"])
                        cnt += 1

                n_exploit = 2 if args.round_tag == "V1" else 3
                _pick(sorted(raw_pool, key=lambda x: x["vpe_score"]["utility"], reverse=True), n_exploit, "vpe_exploit")
                _pick(sorted(raw_pool, key=lambda x: x["vpe_score"]["uncertainty"], reverse=True), 2, "vpe_uncert")
                _pick([x for x in raw_pool if x["source"] == "llm_actor"], 1, "llm_explore")
                _pick([x for x in raw_pool if x["source"].startswith("turbo")], args.workers - len(chosen), "bo_explore")
                _pick(raw_pool, args.workers - len(chosen), "fill")

                # 4. Run ALL G=7 candidates in parallel on real Calibre!
                group_id = "%s|%s|%s_e%d_s%d" % (clip_id, parent_sha[:12], args.round_tag, ep_idx, step)
                jobs = []
                for wi, cand in enumerate(chosen):
                    seen_ep_shas.add(cand["child_sha"])
                    jobs.append(
                        {
                            "worker_tag": "%s_e%d_s%d_w%d" % (args.round_tag, ep_idx, step, wi),
                            "work_dir": "./arena_work/scratch/%s_e%d_s%d_w%d"
                            % (args.round_tag, ep_idx, step, wi),
                            "layout_gds": ep_layout,
                            "gauges_json": ep_gauges,
                            "target_layer": clip["target_layer"],
                            "r0_metrics": r0_metrics,
                            "child_deck": cand["child_deck"],
                        }
                    )

                results = list(pool.map(eval_calibre_job, jobs))

                # 5. Record transitions + update TuRBO surrogate + advance incumbent!
                step_best_cand = None
                step_best_res = None
                step_best_epe = best_epe
                step_rewards = []
                step_fails = 0

                lines_to_append = []
                for cand, res in zip(chosen, results):
                    after_m = res["metrics"]
                    reward, d_max, qfail = compute_composite_reward(
                        cur_metrics, after_m, res["feasible"], res["measurement_valid"]
                    )
                    strong_imp = 1 if (qfail == 0 and d_max >= 0.5) else 0
                    b_pvb = float(cur_metrics.get("pv_band_area_per_target_edge_um") or 0.0)
                    a_pvb = float(after_m.get("pv_band_area_per_target_edge_um") or b_pvb)
                    d_pvb_nm = round((b_pvb - a_pvb) * 1000.0, 4)

                    vec_c, _ = parse_deck_vector(cand["child_deck"])
                    obs_vecs.append(vec_c)
                    obs_rewards.append(reward)
                    step_rewards.append(reward)
                    if qfail:
                        step_fails += 1

                    rec = {
                        "source": "litho_arena_" + cand["source"],
                        "pick_role": cand["pick_role"],
                        "round_tag": args.round_tag,
                        "case_id": cid,
                        "clip_id": clip_id,
                        "domain": clip["domain"],
                        "pattern_family": clip["pattern_family"],
                        "stage": ep_stage,
                        "group_id": group_id,
                        "parent_sha": parent_sha[:16],
                        "child_sha": cand["child_sha"][:16],
                        "before_max_epe_nm": round(float(cur_metrics.get("edge_normal_max_epe_nm") or 0.0), 4),
                        "after_max_epe_nm": round(float(after_m["edge_normal_max_epe_nm"]), 4)
                        if after_m.get("edge_normal_max_epe_nm") is not None
                        else None,
                        "delta_max_epe_nm": round(d_max, 4),
                        "delta_pvb_nm": d_pvb_nm,
                        "quality_failed": qfail,
                        "strong_improve": strong_imp,
                        "reward": reward,
                        "reasons": res["reasons"],
                        "vpe_pred_before": cand["vpe_score"],
                        "text": cand["text"],
                    }
                    lines_to_append.append(json.dumps(rec, ensure_ascii=False))

                    if qfail == 0 and after_m.get("edge_normal_max_epe_nm") is not None:
                        a_epe = float(after_m["edge_normal_max_epe_nm"])
                        if a_epe < step_best_epe - 0.02:
                            step_best_epe = a_epe
                            step_best_cand = cand
                            step_best_res = res

                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines_to_append) + "\n")
                collected += len(lines_to_append)

                # Update incumbent + TuRBO trust region
                if step_best_cand is not None and step_best_res is not None:
                    gain_s = best_epe - step_best_epe
                    best_epe = step_best_epe
                    best_deck = step_best_cand["child_deck"]
                    best_metrics = step_best_res["metrics"]
                    best_hotspots = step_best_res["hotspots"]
                    cur_deck = best_deck
                    cur_metrics = best_metrics
                    cur_hotspots = best_hotspots
                    imp_streak += 1
                    no_imp_streak = 0
                    total_stall_streak = 0
                    if imp_streak >= 2:
                        tr_radius = min(0.75, tr_radius * 1.35)
                        imp_streak = 0
                    recent_hist.append(
                        "Step %d IMPROVED -%.2fnm -> %.2fnm (%s: %s)"
                        % (step, gain_s, best_epe, step_best_cand["source"], step_best_cand["rationale"][:60])
                    )
                    # Update Elite Recipe Bank (clip episodes only)
                    if not use_full_ep:
                        prev_elite = float((elite_bank.get(clip_id) or {}).get("best_epe", 999.0))
                        if best_epe < prev_elite - 0.05:
                            elite_bank[clip_id] = {
                                "best_epe": round(best_epe, 4),
                                "r0_epe": round(float(r0_metrics.get("edge_normal_max_epe_nm") or 0.0), 4),
                                "round_tag": args.round_tag,
                                "deck": best_deck,
                                "metrics": best_metrics,
                                "hotspots": best_hotspots,
                            }
                            elite_path.write_text(json.dumps(elite_bank, indent=2), encoding="utf-8")
                else:
                    no_imp_streak += 1
                    total_stall_streak += 1
                    imp_streak = 0
                    if no_imp_streak >= 2:
                        tr_radius = max(0.08, tr_radius * 0.65)
                        no_imp_streak = 0
                    recent_hist.append(
                        "Step %d NO_GAIN (fails=%d/%d, best_r=%.2f)"
                        % (step, step_fails, len(chosen), max(step_rewards) if step_rewards else -99.0)
                    )

                elapsed_h = (time.perf_counter() - t_start) / 3600.0
                rate_h = (collected - existing_count) / max(1e-4, elapsed_h)
                print(
                    "  s%02d/%02d | wall=%.1fs | cur=%.2fnm (start=%.2fnm) | r=[%.2f..%.2f] fail=%d/%d | tr=%.2f | tot=%d/%d (%.0f/hr)"
                    % (
                        step,
                        ep_steps,
                        time.perf_counter() - step_t0,
                        best_epe,
                        start_epe,
                        min(step_rewards) if step_rewards else 0.0,
                        max(step_rewards) if step_rewards else 0.0,
                        step_fails,
                        len(chosen),
                        tr_radius,
                        collected,
                        args.target_trials,
                        rate_h,
                    ),
                    flush=True,
                )
                if total_stall_streak >= args.max_stall_steps:
                    print("  [EARLY_STOP] %d consecutive stalled steps at %.2fnm -> rotating to next layout!" % (total_stall_streak, best_epe), flush=True)
                    break

            # 6. Periodic Full-Window Verification if clip episode made a solid >=1.5nm improvement!
            if (not use_full_ep) and (start_epe - best_epe) >= 1.5 and collected < args.target_trials:
                fw_job = {
                    "worker_tag": "%s_e%d_fullverify" % (args.round_tag, ep_idx),
                    "work_dir": "./arena_work/scratch/%s_e%d_fullverify" % (args.round_tag, ep_idx),
                    "layout_gds": clip["full_gds"],
                    "gauges_json": clip["full_gauges"],
                    "target_layer": clip["target_layer"],
                    "r0_metrics": clip["full_r0_metrics"],
                    "child_deck": best_deck,
                }
                fw_res = eval_calibre_job(fw_job)
                fw_after = fw_res["metrics"]
                fw_rew, fw_dmax, fw_qf = compute_composite_reward(
                    clip["full_r0_metrics"], fw_after, fw_res["feasible"], fw_res["measurement_valid"]
                )
                fw_rec = {
                    "source": "litho_arena_full_verify",
                    "pick_role": "full_verify",
                    "round_tag": args.round_tag,
                    "case_id": cid,
                    "clip_id": clip_id,
                    "domain": clip["domain"],
                    "pattern_family": clip["pattern_family"],
                    "stage": "full_window",
                    "group_id": "%s|R0_full|%s" % (cid, args.round_tag),
                    "parent_sha": sha256_text(r0_deck)[:16],
                    "child_sha": sha256_text(best_deck)[:16],
                    "before_max_epe_nm": round(float(clip["full_r0_metrics"].get("edge_normal_max_epe_nm") or 0.0), 4),
                    "after_max_epe_nm": round(float(fw_after["edge_normal_max_epe_nm"]), 4)
                    if fw_after.get("edge_normal_max_epe_nm") is not None
                    else None,
                    "delta_max_epe_nm": round(fw_dmax, 4),
                    "delta_pvb_nm": round(
                        (
                            float(clip["full_r0_metrics"].get("pv_band_area_per_target_edge_um") or 0.0)
                            - float(fw_after.get("pv_band_area_per_target_edge_um") or 0.0)
                        )
                        * 1000.0,
                        4,
                    ),
                    "quality_failed": fw_qf,
                    "strong_improve": 1 if (fw_qf == 0 and fw_dmax >= 0.5) else 0,
                    "reward": fw_rew,
                    "reasons": fw_res["reasons"],
                    "text": serialize_transition(
                        domain=clip["domain"],
                        pattern_family=clip["pattern_family"],
                        stage="full_window",
                        before_metrics=clip["full_r0_metrics"],
                        parent_knobs=extract_knobs_from_svrf(r0_deck),
                        raw_diff=unified_diff(r0_deck, best_deck),
                        hotspots_summary="",
                        local_rules_count=0,
                    ),
                }
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(fw_rec, ensure_ascii=False) + "\n")
                collected += 1
                print(
                    "  [FULL_VERIFY] %s: R0=%.2fnm -> %.2fnm (dEPE=%+.2fnm, qf=%d, %.1fs)"
                    % (
                        cid,
                        fw_rec["before_max_epe_nm"],
                        fw_rec["after_max_epe_nm"] or -1.0,
                        fw_dmax,
                        fw_qf,
                        fw_res["wall_s"],
                    ),
                    flush=True,
                )

    print(
        "\n[ARENA %s] COMPLETE! total_trials=%d elapsed=%.2fh"
        % (args.round_tag, collected, (time.perf_counter() - t_start) / 3600.0),
        flush=True,
    )


if __name__ == "__main__":
    main()
