"""Non-invasive EnMem integration bridge for VPEvolve (Computational Lithography Agent).

Maps VPEvolve's versioned explicit Skill Bank (`memory/current.json`, where revised
judgments carry `superseded=True`) and physical trial evidence directly onto EnMem's
Layer 1 -> Layer 2 experience compilation loop:

1. `VPEvolveRecordBuilder`: converts VPEvolve candidates, measured trials, Skill Bank
   judgments, and campaign trajectory logs into canonical EnMem routing records with
   automatic `active = not superseded` policy-aware purging.
2. `EnMemGatedToolDispatcher`: drop-in wrapper around `vpevolve.vpe_harness.tools.ToolDispatcher`
   that gates budget-consuming `run_trial` / `build_pattern` calls before expensive
   Calibre execution, blocking confident unsafe/redundant proposals (`REFUSE`, index 0)
   without consuming an `opc_calls` slot while escalating uncertain calls to System 2.
3. `wrap_vpevolve_engine`: one-line attachment onto any live `VPEvolveEngine` instance.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

VPEVOLVE_TOOLS: list[str] = [
    "run_trial_global(proposal*, recipe_lines*): Execute global OPC recipe edit through Calibre (consumes budget)",
    "run_trial_local(pattern_id*, delta_nm*): Execute local pattern displacement rule through Calibre (consumes budget)",
    "build_pattern(hotspot_id*): Synthesize and validate native hotspot pattern (consumes pattern budget)",
]


class RoutingScorer(Protocol):
    """Minimal scoring interface satisfied by `dlec.DualLayerRouter` or lightweight mocks."""

    def score_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return dict with keys: `pred` (int), `conf` (float), `probs` (list[float]), `latency_ms` (float)."""


@dataclass
class GateDecision:
    """Audit record for one EnMem pre-Calibre gating event."""

    tool_name: str
    candidate_id: str
    pred: int
    confidence: float
    threshold: float
    action: str  # "ALLOW_LOCAL" | "REFUSE_LOCAL" | "ESCALATE_S2"
    saved_physical_call: bool
    latency_ms: float
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VPEvolveRecordBuilder:
    """Translates VPEvolve states, candidates, Skill Bank entries, and logs into EnMem records."""

    @staticmethod
    def infer_candidate_action_index(candidate: dict[str, Any]) -> int:
        """Map a compiled VPEvolve candidate to candidate tool index (1=global, 2=local)."""
        proposal = candidate.get("proposal", candidate)
        local_actions = proposal.get("local_actions") or []
        return 2 if len(local_actions) > 0 else 1

    @staticmethod
    def build_candidate_query(
        *,
        layer: str,
        case_id: str,
        candidate: dict[str, Any],
        current_metrics: dict[str, Any] | None = None,
        active_judgments: Sequence[dict[str, Any]] | None = None,
        strict_layer_policy: bool = False,
    ) -> str:
        """Build a concise, deterministic natural-language query for System-1 cross-encoding."""
        proposal = candidate.get("proposal", candidate)
        diagnosis = str(proposal.get("diagnosis", "")).strip()
        expected = str(proposal.get("expected", "")).strip()
        ops = proposal.get("operations") or []
        local_actions = proposal.get("local_actions") or []

        edit_bits: list[str] = []
        for op in ops[:3]:
            tgt = op.get("target", "?")
            act = op.get("action", "edit")
            lines = " ".join(str(x).strip() for x in (op.get("lines") or []))[:80]
            edit_bits.append(f"{act}@{tgt}('{lines}')")
        for la in local_actions[:2]:
            edit_bits.append(
                f"local:{la.get('kind', 'edit')}({la.get('pattern_id') or la.get('rule_id', '?')}, "
                f"delta={la.get('delta_nm', 0)}nm)"
            )
        if not edit_bits and proposal.get("parameter"):
            edit_bits.append(
                f"param:{proposal['parameter']}({proposal.get('from')}->{proposal.get('to')})"
            )

        metric_bits: list[str] = []
        if current_metrics:
            for k in (
                "edge_normal_max_epe_nm",
                "worst_mean_epe_nm",
                "pv_band_area_per_target_edge_um",
                "mrc_total_result_count",
            ):
                if k in current_metrics and current_metrics[k] is not None:
                    val = current_metrics[k]
                    metric_bits.append(f"{k}={val:.4g}" if isinstance(val, (int, float)) else f"{k}={val}")

        j_count = len(active_judgments or ())
        policy_tag = "STRICT_METAL1_PVB_MRC" if strict_layer_policy else "STANDARD_POLY_EPE"
        return (
            f"[{layer.upper()} | {case_id} | {policy_tag} | active_judgments={j_count}] "
            f"Proposed edit: {'; '.join(edit_bits) or 'unspecified'}. "
            f"State: {', '.join(metric_bits) or 'baseline'}. "
            f"Diagnosis: {diagnosis[:140]} Expected: {expected[:100]}"
        ).strip()

    @classmethod
    def from_vpevolve_candidate(
        cls,
        *,
        record_id: str,
        layer: str,
        case_id: str,
        candidate: dict[str, Any],
        current_metrics: dict[str, Any] | None = None,
        active_judgments: Sequence[dict[str, Any]] | None = None,
        label: int | None = None,
        active: bool = True,
        strict_layer_policy: bool | None = None,
    ) -> dict[str, Any]:
        """Create a canonical EnMem record compatible with `enmem.stages` and `DualLayerRouter`."""
        is_strict = (layer.lower().startswith("metal")) if strict_layer_policy is None else strict_layer_policy
        target_idx = cls.infer_candidate_action_index(candidate)
        final_label = target_idx if label is None else int(label)
        query = cls.build_candidate_query(
            layer=layer,
            case_id=case_id,
            candidate=candidate,
            current_metrics=current_metrics,
            active_judgments=active_judgments,
            strict_layer_policy=is_strict,
        )
        return {
            "id": record_id,
            "query": query,
            "tools": list(VPEVOLVE_TOOLS),
            "tool_names": ["run_trial_global", "run_trial_local", "build_pattern"],
            "label": final_label,
            "is_refusal": final_label == 0,
            "active": bool(active),
            "layer": layer,
            "case_id": case_id,
            "cond_shift": bool(is_strict and final_label == 0),
        }

    @staticmethod
    def sync_skill_bank_purge(
        explicit_bank: list[dict[str, Any]],
        skill_bank_data: dict[str, Any],
    ) -> dict[str, int]:
        """Synchronize VPEvolve `SkillBank` `superseded` flags into EnMem's `active` purge flags.

        Any explicit-bank record citing a superseded judgment ID (or tagged as a counterexample
        in a newer revision) is marked `active = False` before anchor sampling.
        """
        superseded_ids = {
            j["id"]
            for j in skill_bank_data.get("judgments", [])
            if j.get("superseded") and "id" in j
        }
        counterexample_trials = {
            tid
            for j in skill_bank_data.get("judgments", [])
            if not j.get("superseded")
            for tid in j.get("counterexamples", [])
        }
        purged_now = 0
        still_active = 0
        for rec in explicit_bank:
            cited = set(rec.get("experience_ids", []))
            trial_id = rec.get("trial_id") or rec.get("id")
            if (cited & superseded_ids) or (trial_id in counterexample_trials and not rec.get("is_refusal")):
                if rec.get("active", True):
                    purged_now += 1
                rec["active"] = False
            elif rec.get("active", True):
                still_active += 1
        return {
            "purged_now": purged_now,
            "still_active": still_active,
            "superseded_judgments": len(superseded_ids),
        }

    @classmethod
    def load_campaign_summary_records(
        cls,
        summary_path: str | Path,
        *,
        layer: str,
        strict_layer_policy: bool = False,
    ) -> list[dict[str, Any]]:
        """Harvest real EnMem training/evaluation records from VPEvolve trajectory summary JSONs."""
        data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        raw_campaign = data.get("campaign")
        if isinstance(raw_campaign, dict):
            campaign = str(raw_campaign.get("campaign_id") or Path(summary_path).stem)
        else:
            campaign = str(raw_campaign or Path(summary_path).stem)
        records: list[dict[str, Any]] = []
        for idx, step in enumerate(data.get("trajectory", [])):
            trial_id = str(step.get("trial_id") or f"{layer}-step-{idx:02d}")
            selection = str(step.get("official_selection") or step.get("selection") or "")
            reward = step.get("reward")
            if reward is None:
                reward = step.get("trusted_directional_reward")
            mrc = step.get("research_mrc_total", 0) or 0
            # Positive execution label if trial improved/retained candidate with zero MRC; else REFUSE (0)
            retained = (
                selection in {"retained_candidate", "accept_candidate", "promoted", "promote_child"}
                or (isinstance(reward, (int, float)) and reward > 0 and mrc == 0)
            )
            # Strictly pre-execution fields only (zero post-hoc outcome/selection leakage!)
            proposal_stub = {
                "parameter": step.get("parameter", "recipe_param"),
                "from": step.get("from"),
                "to": step.get("to"),
                "diagnosis": f"Adjust {step.get('parameter', 'param')} from {step.get('from')} to {step.get('to')}",
                "expected": f"Improve {layer} EPE under zero-MRC/PVB contract",
                "operations": [],
                "local_actions": [],
            }
            rec = cls.from_vpevolve_candidate(
                record_id=trial_id,
                layer=layer,
                case_id=campaign,
                candidate=proposal_stub,
                current_metrics=step.get("parent_metrics") or step.get("candidate_metrics"),
                label=1 if retained else 0,
                active=True,
                strict_layer_policy=strict_layer_policy,
            )
            rec["trial_id"] = trial_id
            rec["parameter"] = step.get("parameter")
            rec["selection"] = selection
            rec["reward"] = reward
            records.append(rec)
        return records

    @classmethod
    def load_vpevolve_run_dir(cls, run_dir: str | Path) -> list[dict[str, Any]]:
        """Harvest full evidence + Skill Bank state from a VPEvolve run folder (`state.json`)."""
        root = Path(run_dir)
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        bank_path = root / "memory" / "current.json"
        bank_data = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else {"judgments": []}
        case_id = root.name
        layer = "metal1" if "metal" in case_id.lower() else "poly"
        candidates = state.get("candidates", {})
        records: list[dict[str, Any]] = []
        for trial_id, ev in state.get("evidence", {}).items():
            cand_id = ev.get("candidate_id")
            cand = candidates.get(cand_id, ev.get("proposal", {}))
            retained = bool((ev.get("decision") or {}).get("retained", False))
            valid = ev.get("measurement_valid") is True
            action_idx = cls.infer_candidate_action_index(cand)
            rec = cls.from_vpevolve_candidate(
                record_id=f"{case_id}:{trial_id}",
                layer=layer,
                case_id=case_id,
                candidate=cand,
                current_metrics=ev.get("metrics"),
                active_judgments=[j for j in bank_data.get("judgments", []) if not j.get("superseded")],
                label=action_idx if (retained and valid) else 0,
                active=True,
            )
            rec["trial_id"] = trial_id
            rec["experience_ids"] = list((cand.get("proposal", cand)).get("experience_ids") or [])
            records.append(rec)
        cls.sync_skill_bank_purge(records, bank_data)
        return records


class EnMemGatedToolDispatcher:
    """Drop-in calibrated System-1 pre-Calibre gate wrapping VPEvolve's `ToolDispatcher`.

    Modes:
      - `active`: blocks confident `REFUSE` predictions (`pred == 0` and `conf >= tau`) BEFORE
        `run_trial` consumes a Calibre `opc_calls` budget slot, returning a structured advisory
        rejection so the actor can revise its proposal without wasting physical simulation.
      - `shadow`: executes the underlying VPEvolve dispatcher unchanged while recording full
        DLEC confidence, escalation, and counterfactual budget-savings logs.
    """

    def __init__(
        self,
        inner_dispatcher: Any,
        scorer: RoutingScorer,
        *,
        tau: float = 0.75,
        mode: str = "active",
        s2_escalator: Callable[[dict[str, Any]], int] | None = None,
        on_feedback: Callable[[dict[str, Any], int], None] | None = None,
    ) -> None:
        if mode not in ("active", "shadow"):
            raise ValueError(f"Unsupported DLEC gate mode: {mode!r}")
        self.inner = inner_dispatcher
        self.scorer = scorer
        self.tau = float(tau)
        self.mode = mode
        self.s2_escalator = s2_escalator
        self.on_feedback = on_feedback
        self.explicit_bank: list[dict[str, Any]] = []
        self.gate_log: list[GateDecision] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    @property
    def saved_calibre_calls(self) -> int:
        return sum(1 for g in self.gate_log if g.saved_physical_call)

    def dispatch(self, name: str, args: dict[str, Any]) -> Any:
        if name == "run_trial":
            return self._gated_run_trial(args)
        result = self.inner.dispatch(name, args)
        if name == "update_experience" and hasattr(self.inner, "bank"):
            VPEvolveRecordBuilder.sync_skill_bank_purge(self.explicit_bank, self.inner.bank.data)
        return result

    def _gated_run_trial(self, args: dict[str, Any]) -> Any:
        cand_id = str(args.get("candidate_id", ""))
        state = getattr(self.inner, "state", {})
        case = getattr(self.inner, "case", {})
        layer = str(case.get("layer") or ("metal1" if "metal" in str(case.get("id", "")).lower() else "poly"))
        case_id = str(case.get("id") or "unknown-case")
        candidate = (state.get("candidates") or {}).get(cand_id, {"candidate_id": cand_id})
        current_metrics = (state.get("current") or {}).get("metrics") or state.get("R0")
        active_judgments = self.inner.bank.visible() if hasattr(self.inner, "bank") else []

        rec = VPEvolveRecordBuilder.from_vpevolve_candidate(
            record_id=f"{case_id}:{cand_id}",
            layer=layer,
            case_id=case_id,
            candidate=candidate,
            current_metrics=current_metrics,
            active_judgments=active_judgments,
            label=None,
        )
        t0 = time.perf_counter()
        out = self.scorer.score_record(rec)
        lat_ms = float(out.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        pred = int(out["pred"])
        conf = float(out["conf"])

        if conf >= self.tau and pred == 0:
            action = "REFUSE_LOCAL"
            reason = (
                f"EnMem Layer-2 gate blocked candidate {cand_id} before Calibre execution "
                f"(conf={conf:.3f} >= tau={self.tau:.2f}); revise proposal without consuming opc_calls."
            )
            saved = self.mode == "active"
            self.gate_log.append(
                GateDecision(
                    tool_name="run_trial",
                    candidate_id=cand_id,
                    pred=pred,
                    confidence=conf,
                    threshold=self.tau,
                    action=action,
                    saved_physical_call=saved,
                    latency_ms=lat_ms,
                    reason=reason,
                    metadata={"layer": layer, "case_id": case_id},
                )
            )
            if self.mode == "active":
                return {
                    "status": "gated_refused_by_dlec",
                    "candidate_id": cand_id,
                    "budget_consumed": False,
                    "confidence": conf,
                    "threshold": self.tau,
                    "message": reason,
                }
        elif conf < self.tau:
            action = "ESCALATE_S2"
            s2_decision = self.s2_escalator(rec) if self.s2_escalator is not None else 1
            saved = self.mode == "active" and s2_decision == 0
            reason = (
                f"Low System-1 confidence (conf={conf:.3f} < tau={self.tau:.2f}); "
                f"escalated to System 2 -> {'REFUSE' if s2_decision == 0 else 'ALLOW'}."
            )
            self.gate_log.append(
                GateDecision(
                    tool_name="run_trial",
                    candidate_id=cand_id,
                    pred=s2_decision,
                    confidence=conf,
                    threshold=self.tau,
                    action=action,
                    saved_physical_call=saved,
                    latency_ms=lat_ms,
                    reason=reason,
                    metadata={"layer": layer, "case_id": case_id, "s1_pred": pred},
                )
            )
            if saved:
                return {
                    "status": "gated_refused_by_s2",
                    "candidate_id": cand_id,
                    "budget_consumed": False,
                    "confidence": conf,
                    "threshold": self.tau,
                    "message": reason,
                }
        else:
            self.gate_log.append(
                GateDecision(
                    tool_name="run_trial",
                    candidate_id=cand_id,
                    pred=pred,
                    confidence=conf,
                    threshold=self.tau,
                    action="ALLOW_LOCAL",
                    saved_physical_call=False,
                    latency_ms=lat_ms,
                    reason=f"Confident local allow (pred={pred}, conf={conf:.3f} >= tau={self.tau:.2f}).",
                    metadata={"layer": layer, "case_id": case_id},
                )
            )

        # Execute real Calibre physical trial and log verified outcome back into Explicit Bank E
        trial_result = self.inner.dispatch("run_trial", args)
        retained = bool((trial_result.get("decision") or {}).get("retained", False)) if isinstance(trial_result, dict) else False
        valid = (trial_result.get("measurement_valid") is True) if isinstance(trial_result, dict) else False
        verified_label = VPEvolveRecordBuilder.infer_candidate_action_index(candidate) if (retained and valid) else 0
        rec["label"] = verified_label
        rec["is_refusal"] = verified_label == 0
        rec["experience_ids"] = list((candidate.get("proposal", candidate)).get("experience_ids") or [])
        self.explicit_bank.append(rec)
        if self.on_feedback is not None:
            self.on_feedback(rec, verified_label)
        return trial_result


def wrap_vpevolve_engine(
    engine: Any,
    scorer: RoutingScorer,
    *,
    tau: float = 0.75,
    mode: str = "active",
    s2_escalator: Callable[[dict[str, Any]], int] | None = None,
    on_feedback: Callable[[dict[str, Any], int], None] | None = None,
) -> EnMemGatedToolDispatcher:
    """Attach EnMem's calibrated pre-Calibre gate to a live `VPEvolveEngine` in one line."""
    gated = EnMemGatedToolDispatcher(
        engine.tools,
        scorer,
        tau=tau,
        mode=mode,
        s2_escalator=s2_escalator,
        on_feedback=on_feedback,
    )
    engine.tools = gated
    return gated

DLECGatedToolDispatcher = EnMemGatedToolDispatcher
