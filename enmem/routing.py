"""Dual-layer routing: bounded semantic kernel fast channel & calibrated selective gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from enmem.config import EnMemConfig


class SemanticKernelFastChannel:
    """Optional transient associative buffer in representation space (Layer 1B).

    Stores normalized [CLS] embeddings extracted from the query slot together with a
    canonical tool identifier (or fallback slot index) and emits a zero-sum centered
    hinge-cosine logit residual. Cleared via `flush()` immediately after slow compilation.
    """

    def __init__(
        self,
        max_entries: int = 256,
        sim_thresh: float = 0.80,
        top_k: int = 5,
        eta: float = 3.0,
    ) -> None:
        self.max_entries = max_entries
        self.sim_thresh = sim_thresh
        self.top_k = top_k
        self.eta = eta
        # Each tuple: (cpu_float_emb, fallback_slot_idx, recorded_num_cands, optional_tool_id)
        self.entries: list[tuple[torch.Tensor, int, int, Optional[str]]] = []

    def add_feedback(
        self,
        emb: torch.Tensor,
        label_idx: int,
        num_cands: int,
        tool_id: Optional[str] = None,
    ) -> None:
        """Append corrected experience vector with FIFO eviction once buffer reaches M_max."""
        if len(self.entries) >= self.max_entries:
            self.entries.pop(0)
        canon_id = "REFUSE" if (tool_id is None and int(label_idx) == 0) else tool_id
        self.entries.append((emb.detach().cpu().float(), int(label_idx), int(num_cands), canon_id))

    def flush(self) -> None:
        """Purge all transient overrides immediately after Layer-2 compilation."""
        self.entries.clear()

    def compute_delta(
        self,
        emb: torch.Tensor,
        num_cands: int,
        candidate_tool_ids: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """Compute zero-sum centered hinge-cosine logit residual delta_z_F(x)."""
        delta = torch.zeros(num_cands, device=emb.device, dtype=torch.float32)
        if not self.entries or num_cands <= 0:
            return delta

        id_to_slot: dict[str, int] = {"REFUSE": 0}
        if candidate_tool_ids is not None:
            for offset, tid in enumerate(candidate_tool_ids, start=1):
                if offset < num_cands:
                    id_to_slot[str(tid)] = offset

        q_emb = emb.detach().cpu().float()
        scored: list[tuple[float, int]] = []
        denom = max(1e-6, 1.0 - self.sim_thresh)
        for m_emb, m_lbl, _, m_tid in self.entries:
            sim = float(torch.dot(q_emb, m_emb))
            if sim < self.sim_thresh:
                continue
            if candidate_tool_ids is not None and m_tid is not None:
                if m_tid not in id_to_slot:
                    continue
                target_slot = id_to_slot[m_tid]
            else:
                target_slot = m_lbl
            if 0 <= target_slot < num_cands:
                kappa = (sim - self.sim_thresh) / denom
                scored.append((kappa, target_slot))

        if not scored:
            return delta
        scored.sort(key=lambda item: item[0], reverse=True)
        for weight, lbl in scored[: self.top_k]:
            delta[lbl] += self.eta * weight
            delta -= (self.eta * weight) / num_cands
        return delta


@dataclass
class RoutingDecision:
    pred: int
    confidence: float
    escalated: bool
    probs: list[float]


class SelectiveGate:
    """Calibrated confidence gate decoupling Layer-2 local acts from System-2 escalation."""

    def __init__(self, tau: float = 0.75) -> None:
        self.tau = float(tau)

    def should_escalate(self, confidence: float) -> bool:
        return confidence < self.tau


class DualLayerRouter:
    """Unified inference router combining compiled encoder memory, fast kernel F, and gate tau."""

    def __init__(
        self,
        encoder: Any,
        config: Optional[EnMemConfig] = None,
        fast_channel: Optional[SemanticKernelFastChannel] = None,
    ) -> None:
        self.encoder = encoder
        self.config = config or EnMemConfig()
        fc = self.config.fast_channel
        self.fast_channel = fast_channel or SemanticKernelFastChannel(
            max_entries=fc.max_entries,
            sim_thresh=fc.sim_thresh,
            top_k=fc.top_k,
            eta=fc.eta,
        )
        self.gate = SelectiveGate(tau=self.config.gate.tau)

    @torch.no_grad()
    def score_tensor(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_fast: bool = True,
        temp: float = 1.0,
        candidate_tool_ids: Optional[Sequence[str]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (probs, combined_logits, query_cls_embedding) on encoder device."""
        use_bf16 = self.config.encoder.use_bf16 and input_ids.is_cuda
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
            logits, embs = self.encoder.forward_candidates(input_ids, attention_mask)
        logits_f = logits.float()
        if use_fast and self.fast_channel.entries:
            logits_f = logits_f + self.fast_channel.compute_delta(
                embs[0], len(logits_f), candidate_tool_ids=candidate_tool_ids
            )
        probs = F.softmax(logits_f / temp, dim=-1)
        return probs, logits_f, embs[0]

    def decide(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_fast: bool = True,
        temp: float = 1.0,
        candidate_tool_ids: Optional[Sequence[str]] = None,
    ) -> RoutingDecision:
        probs_t, _, _ = self.score_tensor(
            input_ids, attention_mask, use_fast=use_fast, temp=temp, candidate_tool_ids=candidate_tool_ids
        )
        probs = probs_t.cpu().tolist()
        pred = int(torch.argmax(probs_t).item())
        conf = float(max(probs))
        return RoutingDecision(
            pred=pred,
            confidence=conf,
            escalated=self.gate.should_escalate(conf),
            probs=probs,
        )
