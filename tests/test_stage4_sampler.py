"""Unit tests for Stage-4 bidirectional reversal sampling strategies."""

import unittest

from benchmarks.tasks.run_stage4_reversal import (
    flip_to_stage4_reactivated,
    sample_stage4_anchors,
)


class TestStage4ReversalSampler(unittest.TestCase):
    def test_flip_non_mutating_reactivates_original_label(self) -> None:
        rec = {
            "id": "r1",
            "cond_shift": True,
            "cue_mutation": False,
            "label": 0,
            "orig_label": 2,
            "orig_gt_name": "fetch_data",
            "is_refusal": True,
        }
        flipped = flip_to_stage4_reactivated(rec)
        self.assertEqual(flipped["label"], 2)
        self.assertFalse(flipped["is_refusal"])
        self.assertTrue(flipped["stage4_reactivated"])

    def test_stratified_sampler_preserves_minority_mutating_anchors(self) -> None:
        active_s12 = [{"id": f"maj_{i}", "cond_shift": False, "cue_mutation": False} for i in range(600)]
        active_s3 = [{"id": f"min_{i}", "cond_shift": True, "cue_mutation": True} for i in range(15)]
        picked = sample_stage4_anchors(active_s12, active_s3, anchor_budget=100, sampling="stratified")
        min_count = sum(1 for r in picked if r.get("cond_shift") and r.get("cue_mutation"))
        self.assertEqual(len(picked), 100)
        self.assertEqual(min_count, 15)


if __name__ == "__main__":
    unittest.main()
