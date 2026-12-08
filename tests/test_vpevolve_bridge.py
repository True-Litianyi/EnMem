"""Unit & integration tests for the non-invasive DLEC x VPEvolve bridge."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

from enmem.integrations.vpevolve_bridge import (
    DLECGatedToolDispatcher,
    VPEvolveRecordBuilder,
    wrap_vpevolve_engine,
)


class _StubSkillBank:
    def __init__(self, judgments: list[dict[str, Any]]) -> None:
        self.data = {"version": 1, "judgments": judgments}

    def visible(self) -> list[dict[str, Any]]:
        return [j for j in self.data["judgments"] if not j.get("superseded")]


class _StubVPEvolveDispatcher:
    """Minimal contract-compatible stand-in for `vpevolve.vpe_harness.tools.ToolDispatcher`."""

    def __init__(self) -> None:
        self.case = {"id": "metal1-47-very_dense", "layer": "metal1"}
        self.state = {
            "round": 3,
            "R0": {"edge_normal_max_epe_nm": 22.05, "pv_band_area_per_target_edge_um": 0.0050},
            "candidates": {
                "cand-bad": {
                    "proposal": {
                        "diagnosis": "Aggressive sraf_max_offset increase",
                        "expected": "Reduce EPE",
                        "operations": [{"target": "129", "action": "replace", "lines": ["sraf_max_offset 0.35"]}],
                        "local_actions": [],
                        "experience_ids": ["j-old-poly"],
                    }
                },
                "cand-good": {
                    "proposal": {
                        "diagnosis": "Conservative local displacement on hotspot H1",
                        "expected": "Reduce local EPE without PVB regression",
                        "operations": [],
                        "local_actions": [{"kind": "add", "pattern_id": "pat-01", "delta_nm": -1.0}],
                        "experience_ids": ["j-active-metal1"],
                    }
                },
                "cand-edge": {
                    "proposal": {
                        "diagnosis": "Borderline global tuning",
                        "expected": "Uncertain trade-off",
                        "operations": [{"target": "140", "action": "replace", "lines": ["max_iter_movement 0.012"]}],
                        "local_actions": [],
                        "experience_ids": [],
                    }
                },
            },
        }
        self.bank = _StubSkillBank(
            [
                {"id": "j-old-poly", "superseded": False, "counterexamples": []},
                {"id": "j-active-metal1", "superseded": False, "counterexamples": []},
            ]
        )
        self.calibre_calls: list[str] = []

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "run_trial":
            cid = args["candidate_id"]
            self.calibre_calls.append(cid)
            retained = cid == "cand-good"
            return {"candidate_id": cid, "measurement_valid": True, "decision": {"retained": retained}}
        if name == "update_experience":
            self.bank.data["version"] += 1
            self.bank.data["judgments"][0]["superseded"] = True
            return {"version": self.bank.data["version"]}
        return {"ok": True}


class _MockDLECScorer:
    def score_record(self, record: dict[str, Any]) -> dict[str, Any]:
        rid = record["id"]
        if "cand-bad" in rid:
            return {"pred": 0, "conf": 0.94, "probs": [0.94, 0.04, 0.01, 0.01], "latency_ms": 37.5}
        if "cand-good" in rid:
            return {"pred": 2, "conf": 0.91, "probs": [0.05, 0.03, 0.91, 0.01], "latency_ms": 37.2}
        return {"pred": 1, "conf": 0.56, "probs": [0.40, 0.56, 0.02, 0.02], "latency_ms": 38.0}


class TestVPEvolveBridge(unittest.TestCase):
    def test_active_gate_saves_calibre_calls_and_syncs_purge(self) -> None:
        inner = _StubVPEvolveDispatcher()
        engine = type("MockEngine", (), {"tools": inner})()
        s2_calls: list[str] = []

        gated = wrap_vpevolve_engine(
            engine,
            _MockDLECScorer(),
            tau=0.75,
            mode="active",
            s2_escalator=lambda rec: (s2_calls.append(rec["id"]) or 1),
        )

        # 1. Confident bad proposal is blocked BEFORE Calibre runs!
        r_bad = engine.tools.dispatch("run_trial", {"candidate_id": "cand-bad"})
        self.assertEqual(r_bad["status"], "gated_refused_by_dlec")
        self.assertFalse(r_bad["budget_consumed"])
        self.assertEqual(inner.calibre_calls, [])
        self.assertEqual(gated.saved_calibre_calls, 1)

        # 2. Confident valid local edit passes straight through to Calibre
        r_good = engine.tools.dispatch("run_trial", {"candidate_id": "cand-good"})
        self.assertTrue(r_good["decision"]["retained"])
        self.assertEqual(inner.calibre_calls, ["cand-good"])
        self.assertEqual(len(gated.explicit_bank), 1)
        self.assertEqual(gated.explicit_bank[0]["label"], 2)

        # 3. Uncertain proposal (conf=0.56 < 0.75) escalates cleanly to System 2
        engine.tools.dispatch("run_trial", {"candidate_id": "cand-edge"})
        self.assertEqual(len(s2_calls), 1)
        self.assertEqual(inner.calibre_calls, ["cand-good", "cand-edge"])

        # 4. Curator supersedes old judgment -> DLEC automatically purges citing bank entries
        gated.explicit_bank[0]["experience_ids"] = ["j-old-poly"]
        engine.tools.dispatch("update_experience", {"patch": {}})
        self.assertFalse(gated.explicit_bank[0]["active"])

    def test_shadow_mode_never_blocks_calibre(self) -> None:
        inner = _StubVPEvolveDispatcher()
        gated = DLECGatedToolDispatcher(inner, _MockDLECScorer(), tau=0.75, mode="shadow")
        res = gated.dispatch("run_trial", {"candidate_id": "cand-bad"})
        self.assertEqual(res["candidate_id"], "cand-bad")
        self.assertEqual(inner.calibre_calls, ["cand-bad"])
        self.assertEqual(gated.saved_calibre_calls, 0)
        self.assertEqual(gated.gate_log[0].action, "REFUSE_LOCAL")

    def test_campaign_summary_harvester_handles_real_schema(self) -> None:
        poly_p = Path("/Users/andy/Documents/Playground/online-evolution-staging/poly-trajectory-summary-source.json")
        metal_p = Path("/Users/andy/Documents/Playground/online-evolution-staging/metal1-trajectory-summary-source.json")
        if poly_p.exists() and metal_p.exists():
            p_recs = VPEvolveRecordBuilder.load_campaign_summary_records(poly_p, layer="poly")
            m_recs = VPEvolveRecordBuilder.load_campaign_summary_records(metal_p, layer="metal1", strict_layer_policy=True)
            self.assertGreater(len(p_recs), 0)
            self.assertGreater(len(m_recs), 0)
            self.assertTrue(all(len(r["tools"]) == 3 for r in p_recs + m_recs))


if __name__ == "__main__":
    unittest.main()
