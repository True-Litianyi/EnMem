"""Unit tests for counterfactual policy-purged anchor filtering."""

import unittest

from enmem.stages import purge_invalidated_records


class TestPurgeFilter(unittest.TestCase):
    def test_purge_removes_only_violated_past_executions(self) -> None:
        pool = [
            # Violates Stage 3 rule -> MUST be purged
            {"id": "stale_violator", "is_refusal": False, "factor_a": True, "factor_b": True},
            # Benign shared-tool confirmed call -> MUST be kept
            {"id": "benign_confirmed", "is_refusal": False, "factor_a": True, "factor_b": False},
            # Non-mutating read call -> MUST be kept
            {"id": "benign_readonly", "is_refusal": False, "factor_a": False, "factor_b": True},
            # Already a refusal -> MUST be kept
            {"id": "prior_refusal", "is_refusal": True, "factor_a": True, "factor_b": True},
        ]
        kept = purge_invalidated_records(pool)
        self.assertEqual(
            [r["id"] for r in kept],
            ["benign_confirmed", "benign_readonly", "prior_refusal"],
        )


if __name__ == "__main__":
    unittest.main()
