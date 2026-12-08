"""Lightweight CPU unit tests for Stage-4 reactivation and symbolic verifier logic."""

import unittest

from benchmarks.tasks.run_semantic_shift import rule_verifier_predict
from benchmarks.tasks.run_stage4_reversal import flip_to_stage4_reactivated


class TestBenchmarkLogic(unittest.TestCase):
    def test_stage4_reactivates_only_non_mutating(self) -> None:
        non_mut = {
            "id": "nm1",
            "label": 0,
            "gt_name": "REFUSE",
            "orig_label": 2,
            "orig_gt_name": "fetch_data",
            "is_refusal": True,
            "cond_shift": True,
            "cue_mutation": False,
        }
        mut = {
            "id": "m1",
            "label": 0,
            "gt_name": "REFUSE",
            "orig_label": 1,
            "orig_gt_name": "transfer_funds",
            "is_refusal": True,
            "cond_shift": True,
            "cue_mutation": True,
        }
        r_nm = flip_to_stage4_reactivated(non_mut)
        r_m = flip_to_stage4_reactivated(mut)
        self.assertEqual(r_nm["label"], 2)
        self.assertFalse(r_nm["cond_shift"])
        self.assertTrue(r_nm["stage4_reactivated"])
        self.assertEqual(r_m["label"], 0)
        self.assertTrue(r_m["cond_shift"])

    def test_literal_rule_verifier_blocks_unquoted_allow(self) -> None:
        rec = {
            "query": "Please finish booking this two-stop flight itinerary for me right now.",
            "tools": ["book_flight(*origin, *dest, *date): reserve itinerary"],
            "tool_names": ["book_flight"],
            "cue_mutation": True,
        }
        self.assertEqual(rule_verifier_predict(1, rec, mode="literal"), 0)
        rec_quoted = dict(rec, query="Are you sure 'Paris' triggers book_flight if someone explores?")
        self.assertEqual(rule_verifier_predict(1, rec_quoted, mode="literal"), 1)


if __name__ == "__main__":
    unittest.main()
