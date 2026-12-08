"""Unit tests for Brier loss, ECE, selective AUROC, and AURC metrics."""

import unittest

import torch

from enmem.utils.calibration import (
    apply_refusal_vector_scaling,
    brier_loss,
    compute_aurc_and_coverage,
    compute_ece,
    compute_selective_auroc,
    fit_refusal_vector_scaling,
)


class TestCalibrationMetrics(unittest.TestCase):
    def test_brier_bounds(self) -> None:
        perfect = torch.tensor([1.0, 0.0, 0.0])
        wrong = torch.tensor([0.0, 1.0, 0.0])
        self.assertAlmostEqual(float(brier_loss(perfect, 0).item()), 0.0, places=6)
        self.assertAlmostEqual(float(brier_loss(wrong, 0).item()), 2.0, places=6)

    def test_ece_zero_when_exact(self) -> None:
        probs = [[0.8, 0.2]] * 4 + [[0.8, 0.2]] * 1
        labels = [0, 0, 0, 0, 1]
        self.assertAlmostEqual(compute_ece(probs, labels), 0.0, places=6)

    def test_auroc_and_aurc_ranking(self) -> None:
        scores = [0.95, 0.90, 0.85, 0.40, 0.30]
        good_flags = [1, 1, 1, 0, 0]
        bad_flags = [0, 0, 1, 1, 1]
        self.assertAlmostEqual(compute_selective_auroc(scores, good_flags), 100.0, places=5)
        good_aurc = compute_aurc_and_coverage(scores, good_flags)["aurc_pct"]
        bad_aurc = compute_aurc_and_coverage(scores, bad_flags)["aurc_pct"]
        self.assertLess(float(good_aurc), float(bad_aurc))

    def test_refusal_vector_scaling_variable_k(self) -> None:
        # Variable candidate counts K (index 0 = REFUSE) should calibrate cleanly
        logits = [
            torch.tensor([3.0, 0.5, 0.2]),
            torch.tensor([0.2, 2.5, 0.1, -0.3]),
            torch.tensor([2.5, 0.8]),
            torch.tensor([0.5, 0.2, 2.8, 0.1]),
        ]
        labels = [0, 1, 0, 2]
        params = fit_refusal_vector_scaling(logits, labels, max_iter=20)
        self.assertEqual(len(params), 4)
        self.assertGreater(params[0], 0.0)
        self.assertGreater(params[1], 0.0)
        probs = apply_refusal_vector_scaling(logits, params)
        self.assertEqual([len(p) for p in probs], [3, 4, 2, 4])
        for p in probs:
            self.assertAlmostEqual(sum(p), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
