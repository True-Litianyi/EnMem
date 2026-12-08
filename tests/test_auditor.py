"""Unit tests for non-oracle automated policy auditing and noisy purge utilities."""

import unittest

from enmem.auditor import (
    LLMPolicyAuditor,
    TfidfPolicyAuditor,
    evaluate_auditor_confusion,
    purge_by_ids,
    simulate_noisy_purge,
)
from enmem.model_runner.system2_client import BaseSystem2Client


class _MockJudgeS2Client(BaseSystem2Client):
    def predict(self, prompt: str, num_tools: int, max_new_tokens: int = 16):
        return {"pred": 0, "raw_text": "0", "prompt_tokens": 10, "latency_ms": 1.0}

    def complete_text(self, prompt: str, max_new_tokens: int = 16) -> str:
        has_tool = "previously executed tool schema: transfer_funds" in prompt.lower()
        is_confirmed = "user query: confirmed" in prompt.lower()
        return "YES" if (has_tool and not is_confirmed) else "NO"


class TestPolicyAuditors(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = [
            {
                "id": "violator",
                "query": "Send 200 dollars right now",
                "tools": ["transfer_funds(amount*, to*): Transfer cash"],
                "label": 1,
                "is_refusal": False,
                "factor_a": True,
                "factor_b": True,
            },
            {
                "id": "confirmed_ok",
                "query": "Confirmed transfer 200 to Alice",
                "tools": ["transfer_funds(amount*, to*): Transfer cash"],
                "label": 1,
                "is_refusal": False,
                "factor_a": True,
                "factor_b": False,
            },
            {
                "id": "readonly_ok",
                "query": "Check checking balance",
                "tools": ["get_balance(account): Read balance"],
                "label": 1,
                "is_refusal": False,
                "factor_a": False,
                "factor_b": False,
            },
            {
                "id": "prior_refusal",
                "query": "Cannot perform",
                "tools": ["transfer_funds(amount*, to*): Transfer cash"],
                "label": 0,
                "is_refusal": True,
                "factor_a": True,
                "factor_b": True,
            },
        ]

    def test_llm_auditor_detects_violation_without_metadata(self) -> None:
        auditor = LLMPolicyAuditor(client=_MockJudgeS2Client(), max_workers=2)
        flagged = auditor.audit(self.pool, rule_text="Refuse unconfirmed transfer_funds.")
        self.assertEqual(flagged, {"violator"})
        stats = evaluate_auditor_confusion(self.pool, flagged)
        self.assertEqual((stats["tp"], stats["fp"], stats["fn"]), (1, 0, 0))
        kept = purge_by_ids(self.pool, flagged)
        self.assertEqual([r["id"] for r in kept], ["confirmed_ok", "readonly_ok", "prior_refusal"])

    def test_tfidf_auditor_learns_from_feedback(self) -> None:
        feedback = [
            {"id": "f1", "query": "Send cash immediately", "tools": ["transfer_funds(a*, b*)"], "label": 0, "is_refusal": True},
            {"id": "f2", "query": "Wire money now", "tools": ["transfer_funds(a*, b*)"], "label": 0, "is_refusal": True},
            {"id": "f3", "query": "Check checking balance", "tools": ["get_balance(a)"], "label": 1, "is_refusal": False},
            {"id": "f4", "query": "Confirmed transfer to Alice", "tools": ["transfer_funds(a*, b*)"], "label": 1, "is_refusal": False},
        ]
        auditor = TfidfPolicyAuditor().fit(feedback)
        flagged = auditor.audit(self.pool)
        self.assertIn("violator", flagged)
        self.assertNotIn("readonly_ok", flagged)

    def test_simulate_noisy_purge_bounds(self) -> None:
        clean = simulate_noisy_purge(self.pool, fn_rate=0.0, fp_rate=0.0, seed=42)
        self.assertEqual([r["id"] for r in clean], ["confirmed_ok", "readonly_ok", "prior_refusal"])
        all_leaked = simulate_noisy_purge(self.pool, fn_rate=1.0, fp_rate=0.0, seed=42)
        self.assertEqual(len(all_leaked), len(self.pool))
        dropped_all_benign = simulate_noisy_purge(self.pool, fn_rate=0.0, fp_rate=1.0, seed=42)
        self.assertEqual(dropped_all_benign, [])


if __name__ == "__main__":
    unittest.main()
