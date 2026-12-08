"""Leak-free canonical state + SVRF diff serializer for EnMem-VPE-435M."""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Tuple


# Canonical order of editable knobs from R0.svrf
DEFAULT_R0_KNOBS: Dict[str, str] = {
    "sraf_minwidth": "0.03",
    "sraf_maxwidth": "0.035",
    "sraf_maxlength": "0.1",
    "sraf_extension": "0.02",
    "sraf_minlength": "0.08",
    "sraf_minsquarelength": "0.045",
    "sraf_minoffset": "0.05",
    "sraf_maxoffset": "0.3",
    "sraf_minfeaturespace": "0.05",
    "jog_freeze": "0.010",
    "jog_ignore_metric": "0.007",
    "max_opc_move": "0.05",
    "max_iter_movement": "0.005",
    "fragment_min": "0.025",
    "line_end_fragment": "off",
    "fragment_layer_order": "full",
    "fragment_max": "0.060 -minlen 0.200",
    "sraf_frag_min": "0.02",
    "sraf_frag_max": "0.08",
    "feedback": "-0.3 -0.4 -0.5 -0.6 -0.7 -0.6 -0.5 -0.4 -0.3 -0.2",
    "opc_iters": "5+1+1+1+2",
    "sraf_avoid_step": "0.001",
}


def extract_knobs_from_svrf(deck: str) -> Dict[str, str]:
    """Extract canonical editable parameter snapshot from an SVRF deck."""
    knobs = dict(DEFAULT_R0_KNOBS)
    in_sraf_opts = False
    in_sraf_frag = False
    opc_iters: List[str] = []
    avoid_steps: List[str] = []
    for raw_line in deck.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        if s.startswith("sraf_options "):
            in_sraf_opts = True
            continue
        if (s.startswith("fragment_layer METAL_SRAF_INITIAL") or s.startswith("fragment_layer ")) and "SRAF" in s:
            in_sraf_frag = True
            continue
        if s == "}":
            in_sraf_opts = False
            in_sraf_frag = False
            continue
        parts = s.split(None, 1)
        if len(parts) < 2:
            continue
        cmd, val = parts[0], parts[1].strip()
        if in_sraf_opts:
            if cmd in (
                "minwidth",
                "maxwidth",
                "maxlength",
                "extension",
                "minlength",
                "minsquarelength",
                "minoffset",
                "maxoffset",
                "minfeaturespace",
            ):
                knobs["sraf_" + cmd] = val
        elif in_sraf_frag:
            if cmd == "fragment_min":
                knobs["sraf_frag_min"] = val
            elif cmd == "fragment_max":
                knobs["sraf_frag_max"] = val
        else:
            if cmd in (
                "jog_freeze",
                "jog_ignore_metric",
                "max_opc_move",
                "max_iter_movement",
                "fragment_min",
                "line_end_fragment",
                "fragment_layer_order",
                "fragment_max",
                "feedback",
            ):
                knobs[cmd] = val
            elif cmd == "OPC_ITERATION":
                opc_iters.append(val)
            elif cmd == "sraf_print_avoidance":
                m = re.search(r"-step\s+([0-9.]+)", val)
                if m:
                    avoid_steps.append(m.group(1))
    if opc_iters:
        knobs["opc_iters"] = "+".join(opc_iters)
    if avoid_steps:
        knobs["sraf_avoid_step"] = avoid_steps[0]
    return knobs


def update_knobs_from_ops(base_knobs: Dict[str, str], operations: List[dict]) -> Dict[str, str]:
    """Deterministically apply operation dictionaries onto an SVRF knob snapshot."""
    out = dict(base_knobs)
    for op in operations or []:
        if not isinstance(op, dict):
            continue
        cmd = str(op.get("command") or op.get("cmd") or "").strip()
        val = str(op.get("value") or op.get("val") or "").strip()
        if not cmd:
            continue
        if cmd in out:
            out[cmd] = val
        elif ("sraf_" + cmd) in out:
            out["sraf_" + cmd] = val
    return out


def update_knobs_from_diff(parent_knobs: Dict[str, str], raw_diff: str) -> Dict[str, str]:
    """Approximate child knobs by applying `+` lines from unified SVRF diff onto parent_knobs."""
    out = dict(parent_knobs)
    for line in (raw_diff or "").splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        body = line[1:].strip()
        if not body or body.startswith("//") or body.startswith("#"):
            continue
        parts = body.split(None, 1)
        if len(parts) < 2:
            continue
        cmd, val = parts[0], parts[1].strip()
        if cmd in out:
            out[cmd] = val
        elif ("sraf_" + cmd) in out:
            out["sraf_" + cmd] = val
    return out


def unified_svrf_diff(parent_deck: str, child_deck: str) -> str:
    """Compute a unified diff between two SVRF recipe decks."""
    return "".join(
        difflib.unified_diff(
            parent_deck.splitlines(keepends=True),
            child_deck.splitlines(keepends=True),
            fromfile="parent.svrf",
            tofile="child.svrf",
            n=1,
        )
    )


def compact_diff_lines(raw_diff: str, max_lines: int = 24) -> Tuple[List[str], List[str]]:
    """Extract only actual -/+ changed lines from a unified diff (skipping headers)."""
    changed: List[str] = []
    cmds: List[str] = []
    for line in (raw_diff or "").splitlines():
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith(("-", "+")):
            body = line[1:].strip()
            if not body or body.startswith(("//", "#")):
                continue
            changed.append(line[0] + " " + body)
            tok = body.split()[0]
            if tok not in cmds:
                cmds.append(tok)
    if len(changed) > max_lines:
        changed = changed[:max_lines] + ["...(%d more diff lines)" % (len(changed) - max_lines)]
    return changed, cmds


_compact_diff = compact_diff_lines


def _fmt(v: Any, nd: int = 2) -> str:
    try:
        return ("%%.%df" % nd) % float(v) if v is not None else "na"
    except Exception:
        return "na"


def serialize_transition(
    domain: str,
    pattern_family: str,
    stage: str,
    before_metrics: Dict[str, Any],
    parent_knobs: Dict[str, str],
    raw_diff: str,
    hotspots_summary: str = "",
    local_rules_count: int = 0,
) -> str:
    """Render deterministic, leak-free state+action text for EnMem-VPE-435M."""
    bm = before_metrics or {}
    state_str = (
        "max_epe=%snm mean_epe=%snm p95=%snm top10=%snm viol5=%s pvb=%sum mrc=%s sraf_err=%s"
        % (
            _fmt(bm.get("edge_normal_max_epe_nm"), 2),
            _fmt(bm.get("edge_normal_mean_epe_nm"), 3),
            _fmt(bm.get("edge_normal_p95_epe_nm"), 2),
            _fmt(bm.get("edge_normal_top10_mean_epe_nm"), 2),
            _fmt(bm.get("edge_normal_violation_ratio_over_5nm"), 3),
            _fmt(bm.get("pv_band_area_per_target_edge_um"), 5),
            str(bm.get("mrc_total_result_count", "na")),
            str(bm.get("sraf_printability_violation_count", "na")),
        )
    )
    k = parent_knobs or DEFAULT_R0_KNOBS
    knobs_str = (
        "max_opc_move=%s max_iter=%s jog_freeze=%s jog_ign=%s "
        "frag_min=%s frag_max=%s le_frag=%s "
        "feedback=[%s] opc_iters=%s "
        "sraf_w=%s..%s sraf_len=%s..%s sraf_off=%s..%s sraf_sp=%s local_rules=%d"
        % (
            k.get("max_opc_move", "0.05"),
            k.get("max_iter_movement", "0.005"),
            k.get("jog_freeze", "0.010"),
            k.get("jog_ignore_metric", "0.007"),
            k.get("fragment_min", "0.025"),
            k.get("fragment_max", "0.060"),
            k.get("line_end_fragment", "off"),
            k.get("feedback", ""),
            k.get("opc_iters", "5+1+1+1+2"),
            k.get("sraf_minwidth", "0.03"),
            k.get("sraf_maxwidth", "0.035"),
            k.get("sraf_minlength", "0.08"),
            k.get("sraf_maxlength", "0.1"),
            k.get("sraf_minoffset", "0.05"),
            k.get("sraf_maxoffset", "0.3"),
            k.get("sraf_minfeaturespace", "0.05"),
            int(local_rules_count),
        )
    )
    diff_lines, cmds = compact_diff_lines(raw_diff)
    diff_block = "\n".join(diff_lines) if diff_lines else "(local_rule_or_non_global_edit)"
    parts = [
        "[DOMAIN] %s | [FAMILY] %s | [STAGE] %s" % (domain, pattern_family, stage),
        "[STATE] " + state_str,
    ]
    if hotspots_summary:
        parts.append("[HOTSPOTS] " + hotspots_summary)
    parts.append("[PARENT_KNOBS] " + knobs_str)
    parts.append("[EDIT_CMDS] " + (",".join(cmds[:12]) if cmds else "none"))
    parts.append("[EDIT_DIFF]\n" + diff_block)
    return "\n".join(parts)


def serialize_candidate(
    domain: str,
    pattern_family: str,
    before_metrics: Dict[str, Any],
    parent_deck: str,
    child_deck: str,
    stage: str = "full_window",
    hotspots_summary: str = "",
    local_rules_count: int = 0,
) -> str:
    """Serialize a (layout_state, parent_recipe, candidate_child_recipe) transition for EnMemVPEAdvisor."""
    k = extract_knobs_from_svrf(parent_deck)
    raw_diff = unified_svrf_diff(parent_deck, child_deck)
    return serialize_transition(
        domain=domain,
        pattern_family=pattern_family,
        stage=stage,
        before_metrics=before_metrics,
        parent_knobs=k,
        raw_diff=raw_diff,
        hotspots_summary=hotspots_summary,
        local_rules_count=local_rules_count,
    )


def compute_composite_reward(
    before_metrics: Dict[str, Any],
    after_metrics: Dict[str, Any],
    feasible: bool,
    measurement_valid: bool,
) -> Tuple[float, float, int]:
    """Compute composite physical reward for group-relative ranking: (reward, delta_max_epe_nm, quality_failed_int)."""
    if (not measurement_valid) or (after_metrics is None):
        return -15.0, -10.0, 1
    b_max = before_metrics.get("edge_normal_max_epe_nm")
    a_max = after_metrics.get("edge_normal_max_epe_nm")
    if b_max is None or a_max is None:
        return -15.0, -10.0, 1
    d_max = float(b_max) - float(a_max)
    b_mean = float(before_metrics.get("edge_normal_mean_epe_nm") or 0.0)
    a_mean = float(after_metrics.get("edge_normal_mean_epe_nm") or 0.0)
    d_mean = b_mean - a_mean
    b_pvb = float(before_metrics.get("pv_band_area_per_target_edge_um") or 0.0)
    a_pvb = float(after_metrics.get("pv_band_area_per_target_edge_um") or 0.0)
    d_pvb_nm = (b_pvb - a_pvb) * 1000.0
    mrc = int(after_metrics.get("mrc_total_result_count") or 0)
    sraf_err = int(after_metrics.get("sraf_printability_violation_count") or 0)

    if (not feasible) or mrc > 0 or sraf_err > 0:
        pen = -6.0 - 0.5 * min(mrc + sraf_err, 10) + 0.1 * max(-10.0, min(5.0, d_max))
        return round(pen, 4), round(d_max, 4), 1

    deep_bonus = 0.0
    if a_max < 12.0 and d_max > 0:
        deep_bonus = 0.35 * d_max
    if a_max < 8.0 and d_max > 0:
        deep_bonus = 0.70 * d_max
    reward = d_max + deep_bonus + 0.8 * d_mean + 0.25 * d_pvb_nm
    return round(reward, 4), round(d_max, 4), 0
