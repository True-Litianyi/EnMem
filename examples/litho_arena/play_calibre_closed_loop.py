"""Plug-and-play closed-loop OPC player with EnMem-VPE-435M and FreePDK45 layouts.

Usage (dry-run verification without Calibre or external LLM):
  python examples/litho_arena/play_calibre_closed_loop.py \
    --case metal_09 --ckpt checkpoints/enmem_vpe_435m_v4.safetensors --dry-run

Usage (live closed-loop Calibre optimization with your own Calibre + LLM endpoint):
  export CALIBRE_HOME=/path/to/calibre
  export LITHO_MODEL_ROOT=/path/to/calibre_litho_models
  export VPEVOLVE_REPO=/path/to/vpevolve
  export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
  export OPENAI_MODEL=Qwen/Qwen3-32B
  python examples/litho_arena/play_calibre_closed_loop.py \
    --case metal_09 --ckpt checkpoints/enmem_vpe_435m_v4.safetensors --rule ev --rounds 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _arena_env import (  # noqa: E402
    DEFAULT_LAYOUTS_DIR,
    call_openai_chat,
    ensure_vpevolve,
    load_cases_catalog,
    load_or_build_request,
    render_svrf_for_model,
)
from enmem.litho_vpe import EnMemVPEAdvisor, serialize_candidate  # noqa: E402


def _sha256(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _summarize_hotspots(hotspots: List[dict]) -> str:
    parts = []
    for i, h in enumerate((hotspots or [])[:4], start=1):
        val = h.get("signed_epe_nm")
        if val is None:
            val = h.get("magnitude_epe_nm")
        if val is not None:
            parts.append(f"hs{i}:{float(val):+.1f}nm")
    return " ".join(parts)


def _replace_svrf_line(deck: str, command: str, new_value: str) -> str:
    lines = deck.splitlines()
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(command + " "):
            indent = line[: len(line) - len(line.lstrip())]
            lines[idx] = f"{indent}{command} {new_value}"
            return "\n".join(lines) + ("\n" if deck.endswith("\n") else "")
    return deck


def _dry_run_candidates(r0_deck: str) -> List[Tuple[str, str]]:
    """Build four sample SVRF recipe perturbations to exercise EnMem-VPE offline."""
    return [
        ("Conservative max_opc_move=0.055", _replace_svrf_line(r0_deck, "max_opc_move", "0.055")),
        ("Balanced max_opc_move=0.075", _replace_svrf_line(r0_deck, "max_opc_move", "0.075")),
        (
            "Strong feedback + max_opc_move=0.085",
            _replace_svrf_line(
                _replace_svrf_line(r0_deck, "max_opc_move", "0.085"),
                "feedback",
                "-0.4 -0.5 -0.6 -0.7 -0.8 -0.7 -0.6 -0.5 -0.4 -0.3",
            ),
        ),
        (
            "Aggressive frag_min=0.014, max_opc_move=0.120",
            _replace_svrf_line(_replace_svrf_line(r0_deck, "max_opc_move", "0.120"), "fragment_min", "0.014"),
        ),
    ]


def propose_candidates_llm(
    parent_deck: str,
    domain: str,
    pattern_family: str,
    cur_metrics: dict,
    hotspots: List[dict],
    history: List[str],
    seen_shas: set[str],
    llm_url: str,
    llm_model: str,
    n_cands: int = 8,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    from vpevolve.environment.kernels.operations import apply_operations, catalog

    cat = catalog(parent_deck)
    cat_text = "\n".join(f"  id={r['id']} | {r['scope']} | {r['line']}" for r in cat)
    hist_text = "\n".join(history[-8:]) if history else "(Round 1 from R0)"
    prompt = (
        f"You are an expert semiconductor OPC engineer optimizing a Calibre SVRF recipe on a {domain} ({pattern_family}) layout.\n"
        f"Current incumbent: max_epe={float(cur_metrics.get('edge_normal_max_epe_nm') or 0.0):.2f}nm, "
        f"mean_epe={float(cur_metrics.get('edge_normal_mean_epe_nm') or 0.0):.3f}nm, "
        f"p95={float(cur_metrics.get('edge_normal_p95_epe_nm') or 0.0):.2f}nm, "
        f"pvb={float(cur_metrics.get('pv_band_area_per_target_edge_um') or 0.0):.5f}um, "
        f"mrc={cur_metrics.get('mrc_total_result_count', 0)}, "
        f"sraf_err={cur_metrics.get('sraf_printability_violation_count', 0)}\n"
        f"Top hotspots: {_summarize_hotspots(hotspots) or 'na'}\n"
        f"History:\n{hist_text}\n\n"
        f"Editable SVRF catalog (ONLY use exact target ids, action='replace'):\n{cat_text}\n\n"
        f"Propose {n_cands} DISTINCT candidate SVRF edits ranked #1 to #{n_cands} minimizing max_epe while keeping mrc=0, sraf_err=0, and mean_epe/pvb <= 1.05x R0.\n"
        'Return ONLY JSON: {"candidates": [{"rationale": "...", "operations": [{"target": "128", "action": "replace", "lines": ["max_opc_move 0.075"]}]}]}'
    )

    out: List[Tuple[str, str]] = []
    local_seen = set(seen_shas)
    for attempt in range(2):
        res = call_openai_chat(
            llm_url,
            llm_model,
            [{"role": "user", "content": prompt}],
            temperature=0.45 if attempt == 0 else 0.75,
            seed=seed + attempt,
        )
        raw = res["choices"][0]["message"]["content"]
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            continue
        try:
            cands = json.loads(m.group(0)).get("candidates") or []
        except Exception:
            continue
        for c in cands:
            ops = c.get("operations") or []
            if not ops:
                continue
            try:
                child = apply_operations(parent_deck, ops)
            except Exception:
                continue
            sha = _sha256(child)
            if sha in local_seen:
                continue
            local_seen.add(sha)
            out.append((str(c.get("rationale") or "")[:120], child))
            if len(out) >= n_cands:
                return out
    return out


def run_calibre_eval(
    *,
    vpe_repo: Path,
    layout_gds: Path,
    gauges_json: Path,
    deck: str,
    target_layer: int,
    work_dir: Path,
    tmpdir: Path,
    request_template: Optional[Path] = None,
) -> dict:
    from vpevolve.environment import physical

    work_dir.mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    recipe_path = work_dir / "recipe.svrf"
    recipe_path.write_text(deck, encoding="utf-8")
    req = load_or_build_request(
        target_gds=layout_gds,
        gauges_json=gauges_json,
        recipe_path=recipe_path,
        target_layer=target_layer,
        work_dir=work_dir,
        tmpdir=tmpdir,
        request_template=request_template,
        vpevolve_repo=vpe_repo,
    )
    req_p = work_dir / "request.json"
    res_p = work_dir / "response.json"
    req_p.write_text(json.dumps(req, indent=2), encoding="utf-8")
    physical.backend(req_p, res_p)
    return json.loads(res_p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Play closed-loop OPC optimization with EnMem-VPE-435M and FreePDK45 layouts")
    ap.add_argument("--case", default="metal_09", help="FreePDK45 case id (metal_01..10, poly_01..10)")
    ap.add_argument("--layouts-dir", default=str(DEFAULT_LAYOUTS_DIR))
    ap.add_argument("--ckpt", default="checkpoints/enmem_vpe_435m_v4.safetensors", help="Local .pt/.safetensors checkpoint or HF repo/file")
    ap.add_argument("--rule", choices=["ev", "linear"], default="ev")
    ap.add_argument("--device", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Score sample SVRF perturbations offline without Calibre or an LLM")
    ap.add_argument("--vpevolve-repo", default=os.environ.get("VPEVOLVE_REPO", "./vpevolve"))
    ap.add_argument("--calibre-home", default=os.environ.get("CALIBRE_HOME", ""))
    ap.add_argument("--litho-model-root", default=os.environ.get("LITHO_MODEL_ROOT", ""))
    ap.add_argument("--request-template", default=None)
    ap.add_argument("--llm-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm-model", default=os.environ.get("OPENAI_MODEL", "Qwen/Qwen3-32B"))
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--n-cands", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workdir", default="results/litho_play")
    args = ap.parse_args()

    cases = {c["case_id"]: c for c in load_cases_catalog(args.layouts_dir)}
    if args.case not in cases:
        raise ValueError(f"Unknown case {args.case!r}. Available: {sorted(cases)}")
    meta = cases[args.case]
    case_dir = Path(args.layouts_dir) / "cases" / args.case
    r0_raw = (case_dir / "R0.svrf").read_text(encoding="utf-8")

    advisor = EnMemVPEAdvisor(
        args.ckpt,
        device=args.device,
        local_files_only=args.local_files_only,
        decision_rule=args.rule,
    )

    if args.dry_run:
        demo_metrics = {
            "edge_normal_max_epe_nm": 27.49 if meta["domain"] == "metal" else 17.69,
            "edge_normal_mean_epe_nm": 1.00,
            "edge_normal_p95_epe_nm": 4.97,
            "edge_normal_top10_mean_epe_nm": 22.1,
            "edge_normal_violation_ratio_over_5nm": 0.05,
            "pv_band_area_per_target_edge_um": 0.0049,
            "mrc_total_result_count": 0,
            "sraf_printability_violation_count": 0,
        }
        cands = _dry_run_candidates(r0_raw)
        texts = [
            serialize_candidate(
                domain=meta["domain"],
                pattern_family=meta["pattern_family"],
                before_metrics=demo_metrics,
                parent_deck=r0_raw,
                child_deck=deck,
            )
            for _, deck in cands
        ]
        t0 = time.perf_counter()
        scores = advisor.score_candidates(texts, decision_rule=args.rule)
        best_idx = max(range(len(scores)), key=lambda i: scores[i]["utility"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[DRY-RUN] {args.case} ({meta['pattern_family']}) | tag={advisor.tag} | rule={args.rule} | {elapsed_ms:.1f} ms")
        for i, ((label, _), sc) in enumerate(zip(cands, scores)):
            mark = " <-- BEST" if i == best_idx else ""
            print(
                f"  [{i}] {label:42s} util={sc['utility']:+.4f} p_fail={sc['p_fail']:.3f} "
                f"p_imp={sc['p_imp']:.3f} dEPE={sc['pred_delta_nm']:+.3f}nm{mark}"
            )
        return

    if args.calibre_home:
        os.environ["CALIBRE_HOME"] = args.calibre_home
        os.environ["MGC_HOME"] = args.calibre_home
        os.environ["PATH"] = f"{args.calibre_home}/bin:" + os.environ.get("PATH", "")

    vpe_repo = ensure_vpevolve(args.vpevolve_repo)
    from vpevolve.environment import measurement, objective

    work_root = Path(args.workdir) / args.case
    work_root.mkdir(parents=True, exist_ok=True)
    r0_deck = render_svrf_for_model(case_dir / "R0.svrf", args.litho_model_root)
    layout_gds = (case_dir / "layout.gds").resolve()
    gauges_json = (work_root / "gauges.json").resolve()
    layer = int(meta["target_layer"][0])
    if not gauges_json.exists():
        measurement.freeze(layout_gds, gauges_json, layer, meta["core_bbox_um"])

    tpl_path = Path(args.request_template) if args.request_template else None
    r0_resp = run_calibre_eval(
        vpe_repo=vpe_repo,
        layout_gds=layout_gds,
        gauges_json=gauges_json,
        deck=r0_deck,
        target_layer=layer,
        work_dir=work_root / "R0",
        tmpdir=work_root / "tmp_r0",
        request_template=tpl_path,
    )
    r0_m = r0_resp.get("metrics") or {}
    r0_max = float(r0_m.get("edge_normal_max_epe_nm") or 999.0)
    cur_deck, cur_m, cur_hs = r0_deck, r0_m, (r0_resp.get("hotspots") or [])[:8]
    cur_best = r0_max
    seen = {_sha256(r0_deck)}
    history: List[str] = []
    trace = []
    print(f"[LIVE] {args.case} R0 MaxEPE={r0_max:.2f}nm | advisor={advisor.tag} rule={args.rule}", flush=True)

    for rnd in range(1, args.rounds + 1):
        cands = propose_candidates_llm(
            cur_deck,
            meta["domain"],
            meta["pattern_family"],
            cur_m,
            cur_hs,
            history,
            seen,
            args.llm_url,
            args.llm_model,
            n_cands=args.n_cands,
            seed=args.seed + rnd * 17,
        )
        if not cands:
            break
        texts = [
            serialize_candidate(
                domain=meta["domain"],
                pattern_family=meta["pattern_family"],
                before_metrics=cur_m,
                parent_deck=cur_deck,
                child_deck=deck,
                hotspots_summary=_summarize_hotspots(cur_hs),
            )
            for _, deck in cands
        ]
        scores = advisor.score_candidates(texts, decision_rule=args.rule)
        idx = max(range(len(scores)), key=lambda i: scores[i]["utility"])
        rationale, pick_deck = cands[idx]
        seen.add(_sha256(pick_deck))

        tmpdir = work_root / f"tmp_r{rnd}"
        resp = run_calibre_eval(
            vpe_repo=vpe_repo,
            layout_gds=layout_gds,
            gauges_json=gauges_json,
            deck=pick_deck,
            target_layer=layer,
            work_dir=work_root / f"T{rnd}",
            tmpdir=tmpdir,
            request_template=tpl_path,
        )
        shutil.rmtree(tmpdir, ignore_errors=True)
        after_m = resp.get("metrics") or {}
        after_max = after_m.get("edge_normal_max_epe_nm")
        ok = objective.assess(r0_m, after_m, quality_ratio=1.05) if after_m else False
        failed = (not ok) or (after_max is None) or int(after_m.get("mrc_total_result_count") or 0) > 0
        improved = (not failed) and float(after_max) < cur_best
        if improved:
            cur_best = float(after_max)
            cur_deck, cur_m, cur_hs = pick_deck, after_m, (resp.get("hotspots") or [])[:8]
            (work_root / "best.svrf").write_text(cur_deck, encoding="utf-8")
        history.append(f"T{rnd}: {'FAIL' if failed else f'{float(after_max):.2f}nm'} | {rationale[:60]}")
        trace.append({"round": rnd, "after_max_epe_nm": after_max, "failed": failed, "improved": improved, "best_nm": cur_best, "advisor": scores[idx]})
        print(f"  T{rnd:02d}: after={after_max} failed={failed} best={cur_best:.2f}nm", flush=True)

    (work_root / "play_summary.json").write_text(
        json.dumps({"case": args.case, "r0_nm": r0_max, "best_nm": cur_best, "rule": args.rule, "trace": trace}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
