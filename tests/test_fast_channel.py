"""Unit tests for SemanticKernelFastChannel, DualLayerRouter, and SelectiveGate."""

import unittest

import torch
import torch.nn as nn

from enmem.config import DLECConfig, EnMemConfig
from enmem.routing import DualLayerRouter, SemanticKernelFastChannel


class _DummyEncoder(nn.Module):
    def forward_candidates(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        num_cands = input_ids.shape[0]
        logits = torch.tensor([0.2] * num_cands, dtype=torch.float32)
        embs = torch.zeros((num_cands, 4), dtype=torch.float32)
        embs[:, 0] = 1.0
        return logits, embs


class TestFastChannelAndRouter(unittest.TestCase):
    def test_zero_sum_and_cosine_cutoff(self) -> None:
        fc = SemanticKernelFastChannel(max_entries=4, sim_thresh=0.80, top_k=3, eta=3.0)
        q = torch.tensor([1.0, 0.0, 0.0, 0.0])
        ortho = torch.tensor([0.0, 1.0, 0.0, 0.0])

        fc.add_feedback(ortho, label_idx=0, num_cands=4)
        self.assertTrue(torch.allclose(fc.compute_delta(q, 4), torch.zeros(4)))

        fc.add_feedback(q, label_idx=2, num_cands=4)
        delta = fc.compute_delta(q, 4)
        self.assertAlmostEqual(float(delta.sum().item()), 0.0, places=5)
        self.assertGreater(float(delta[2].item()), float(delta[0].item()))

    def test_permutation_invariant_tool_id_lookup(self) -> None:
        fc = SemanticKernelFastChannel(max_entries=4, sim_thresh=0.50, top_k=2, eta=3.0)
        q = torch.tensor([1.0, 0.0, 0.0])
        fc.add_feedback(q, label_idx=1, num_cands=3, tool_id="send_payment")
        delta = fc.compute_delta(q, 3, candidate_tool_ids=["search_docs", "send_payment"])
        self.assertGreater(float(delta[2].item()), float(delta[1].item()))
        self.assertAlmostEqual(float(delta.sum().item()), 0.0, places=5)

    def test_fifo_cap_and_flush(self) -> None:
        fc = SemanticKernelFastChannel(max_entries=2, sim_thresh=0.50)
        emb = torch.tensor([1.0, 0.0, 0.0])
        for lbl in (0, 1, 2):
            fc.add_feedback(emb, label_idx=lbl, num_cands=3)
        self.assertEqual(len(fc.entries), 2)
        self.assertEqual([e[1] for e in fc.entries], [1, 2])
        fc.flush()
        self.assertEqual(len(fc.entries), 0)
        self.assertTrue(torch.allclose(fc.compute_delta(emb, 3), torch.zeros(3)))

    def test_router_gate_and_config_alias(self) -> None:
        self.assertIs(DLECConfig, EnMemConfig)
        router = DualLayerRouter(encoder=_DummyEncoder(), config=EnMemConfig())
        ids = torch.ones((3, 5), dtype=torch.long)
        mask = torch.ones((3, 5), dtype=torch.long)
        decision = router.decide(ids, mask)
        self.assertAlmostEqual(decision.confidence, 1.0 / 3.0, places=5)
        self.assertTrue(decision.escalated)


if __name__ == "__main__":
    unittest.main()
