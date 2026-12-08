"""EnMem-VPE-435M: IP-Preserving Black-Box Compiled OPC Experience Encoder.

Compiled via EnMem (Brier Proper Scoring Rules + Continual Replay) from Litho-Arena
self-play (TuRBO-BO + 100B Actor + Group-Relative Preference Ranking).
Zero plaintext experience cards or proprietary rules are stored or emitted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


def _resolve_backbone_path(model_name: str, local_files_only: bool) -> str:
    if not local_files_only or Path(model_name).exists():
        return model_name
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=model_name, local_files_only=True)
    except Exception:
        return model_name


class EnMemVPECritic(nn.Module):
    """435M DeBERTa-v3-large compiled black-box physical OPC intuition encoder."""

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-large",
        dropout: float = 0.1,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        resolved = _resolve_backbone_path(model_name, local_files_only=local_files_only)
        self.config = AutoConfig.from_pretrained(resolved, local_files_only=local_files_only)
        self.encoder = AutoModel.from_pretrained(resolved, config=self.config, local_files_only=local_files_only)
        h = self.config.hidden_size
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.head_fail = nn.Linear(h, 1)
        self.head_imp = nn.Linear(h, 1)
        self.head_delta = nn.Linear(h, 1)
        self.head_rank = nn.Linear(h, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        tok = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(tok.dtype)
        pooled = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        feat = self.drop(self.norm(pooled))
        return {
            "logit_fail": self.head_fail(feat).squeeze(-1),
            "logit_imp": self.head_imp(feat).squeeze(-1),
            "pred_delta": self.head_delta(feat).squeeze(-1),
            "rank_score": self.head_rank(feat).squeeze(-1),
            "embedding": F.normalize(pooled.float(), dim=-1),
        }


def compute_candidate_utility(
    p_fail: float,
    p_imp: float,
    pred_delta_nm: float,
    rank_score: float,
    rule: str = "ev",
    fail_veto_threshold: float = 0.70,
) -> float:
    """Compute Expected-Gain ('ev') or penalized ('linear') candidate utility."""
    if rule == "linear":
        return float(0.5 * rank_score + 0.3 * pred_delta_nm - 3.0 * p_fail + 1.2 * p_imp)
    veto = 0.5 if p_fail > fail_veto_threshold else 0.0
    return float((1.0 - p_fail) * (max(0.0, pred_delta_nm) + 2.0 * p_imp) - veto)


class EnMemVPEAdvisor:
    """Drop-in black-box experience advisor for VPEvolve candidate re-ranking."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: Optional[str] = None,
        local_files_only: bool = False,
        fail_veto_threshold: float = 0.70,
        decision_rule: str = "ev",
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fail_veto_threshold = float(fail_veto_threshold)
        self.decision_rule = str(decision_rule)

        ckpt_str = str(ckpt_path)
        p = Path(ckpt_str)
        if not p.exists() and "/" in ckpt_str and not ckpt_str.startswith("/") and not local_files_only:
            from huggingface_hub import hf_hub_download

            repo_id, _, filename = ckpt_str.rpartition("/")
            if filename.endswith((".pt", ".safetensors")):
                p = Path(hf_hub_download(repo_id=repo_id, filename=filename))

        if p.suffix == ".safetensors":
            from safetensors import safe_open
            from safetensors.torch import load_file

            meta = {}
            with safe_open(str(p), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
            state_dict = load_file(str(p), device="cpu")
            self.tag = str(meta.get("tag", p.stem))
            self.model_name = str(meta.get("model_name", "microsoft/deberta-v3-large"))
            self.max_len = int(meta.get("max_len", 384))
        else:
            sd = torch.load(str(p), map_location="cpu", weights_only=False)
            self.tag = str(sd.get("tag", p.stem))
            self.model_name = str(sd.get("model_name", "microsoft/deberta-v3-large"))
            self.max_len = int(sd.get("max_len", 384))
            state_dict = sd["state_dict"] if "state_dict" in sd else sd

        resolved_name = _resolve_backbone_path(self.model_name, local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_name, local_files_only=local_files_only)
        self.model = EnMemVPECritic(resolved_name, local_files_only=local_files_only).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    @torch.no_grad()
    def score_candidates(self, texts: List[str], decision_rule: Optional[str] = None) -> List[dict]:
        """Score serialized candidate SVRF edits in <20 ms on a single GPU."""
        if not texts:
            return []
        rule = decision_rule or self.decision_rule
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        use_bf16 = self.device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
            out = self.model(ids, mask)
        pf = torch.sigmoid(out["logit_fail"].float()).cpu().numpy()
        pi = torch.sigmoid(out["logit_imp"].float()).cpu().numpy()
        pd = out["pred_delta"].float().cpu().numpy()
        rs = out["rank_score"].float().cpu().numpy()
        unc = pf * (1.0 - pf) + pi * (1.0 - pi)
        rows = []
        for i in range(len(texts)):
            util = compute_candidate_utility(
                float(pf[i]),
                float(pi[i]),
                float(pd[i]),
                float(rs[i]),
                rule=rule,
                fail_veto_threshold=self.fail_veto_threshold,
            )
            rows.append(
                {
                    "p_fail": round(float(pf[i]), 5),
                    "p_imp": round(float(pi[i]), 5),
                    "pred_delta_nm": round(float(pd[i]), 4),
                    "rank_score": round(float(rs[i]), 4),
                    "ev_score": round(float(util), 4),
                    "utility": round(float(util), 4),
                    "uncertainty": round(float(unc[i]), 5),
                }
            )
        return rows

    def pick_best(self, texts: List[str], decision_rule: Optional[str] = None) -> int:
        scores = self.score_candidates(texts, decision_rule=decision_rule)
        return max(range(len(scores)), key=lambda i: scores[i]["utility"])


DLECMultiHeadCritic = EnMemVPECritic
DLECVPEAdvisor = EnMemVPEAdvisor
