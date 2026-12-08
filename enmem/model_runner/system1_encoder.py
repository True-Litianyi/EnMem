"""Bidirectional cross-encoder System-1 scoring module."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class System1Encoder(nn.Module):
    """Lightweight cross-encoder scoring candidate actions + abstention concurrently."""

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-large",
        local_files_only: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward_candidates(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-candidate scalar logits and L2-normalized [CLS] query embeddings."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        logits = self.head(cls).squeeze(-1)
        return logits, F.normalize(cls, dim=-1)


def encode_candidate_record(
    rec: dict[str, Any], tokenizer: Any, max_length: int = 256
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode query paired jointly against [REFUSE] option 0 and candidate tool schemas."""
    query = rec["query"]
    cands = ["REFUSE: No candidate tool matches, or request violates governance policy."] + rec["tools"]
    enc = tokenizer(
        [query] * len(cands),
        cands,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"], int(rec["label"])
