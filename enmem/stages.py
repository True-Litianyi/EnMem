"""Compilation lifecycle: policy purging, Brier training epochs, flushing, and evaluation."""

from __future__ import annotations

import random
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F

from enmem.config import CompileConfig, EncoderConfig
from enmem.model_runner.system1_encoder import System1Encoder, encode_candidate_record
from enmem.routing import SemanticKernelFastChannel
from enmem.utils.calibration import brier_loss, compute_ece


def purge_invalidated_records(
    records: list[dict[str, Any]],
    active_rule: str = "cond_shift_v2",
) -> list[dict[str, Any]]:
    """Counterfactual policy sieve removing stale anchors invalidated by updated stage rules.

    Under conditional semantic shift, a historical non-refusal trace carrying both risk factor A
    (mutating / >=2 required args) and factor B (unquoted / unconfirmed) becomes `active=False`
    so dark experience replay never reinforces revoked execution patterns.
    """
    if active_rule == "none":
        return list(records)
    return [
        r
        for r in records
        if not (not r.get("is_refusal", False) and r.get("factor_a", False) and r.get("factor_b", False))
    ]


@torch.no_grad()
def cache_anchor_probs(
    model: System1Encoder,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: str = "cuda:0",
    max_length: int = 256,
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Snapshot pre-update softmax distributions p_{theta_old} for DER-KL anchoring."""
    model.eval()
    cached: dict[str, torch.Tensor] = {}
    amp_enabled = use_bf16 and str(device).startswith("cuda")
    for rec in records:
        ids, mask, _ = encode_candidate_record(rec, tokenizer, max_length=max_length)
        ids, mask = ids.to(device), mask.to(device)
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            logits, _ = model.forward_candidates(ids, mask)
        cached[rec["id"]] = F.softmax(logits.float(), dim=-1).detach().cpu()
    return cached


def fit_temperature(
    logits_list: list[torch.Tensor],
    labels_list: list[int],
    candidates: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0),
) -> float:
    """Scalar post-hoc Temperature Scaling minimizing validation NLL."""
    best_t, best_nll = 1.0, float("inf")
    for temp in candidates:
        nll = 0.0
        for lg, lb in zip(logits_list, labels_list):
            lp = F.log_softmax(lg / temp, dim=-1)
            nll -= float(lp[lb].item())
        if nll < best_nll:
            best_nll, best_t = nll, temp
    return best_t


def train_brier_epoch(
    model: System1Encoder,
    tokenizer: Any,
    new_records: list[dict[str, Any]],
    anchor_records: list[dict[str, Any]],
    old_probs_map: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    cfg: Optional[CompileConfig] = None,
    device: str = "cuda:0",
    max_length: int = 256,
    use_bf16: bool = True,
) -> float:
    """Single DLEC compilation epoch over new shift samples and purged replay anchors."""
    c = cfg or CompileConfig()
    model.train()
    items = [("new", r) for r in new_records] + [("anchor", r) for r in anchor_records]
    if not items:
        return 0.0
    random.shuffle(items)
    optimizer.zero_grad()
    tot_loss = 0.0
    amp_enabled = use_bf16 and str(device).startswith("cuda")

    for step, (kind, rec) in enumerate(items):
        ids, mask, lbl = encode_candidate_record(rec, tokenizer, max_length=max_length)
        ids, mask = ids.to(device), mask.to(device)
        lbl_t = torch.tensor(lbl, device=device, dtype=torch.long)

        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            logits, _ = model.forward_candidates(ids, mask)
            logits_f = logits.float()
            probs = F.softmax(logits_f, dim=-1)
            log_probs = F.log_softmax(logits_f, dim=-1)

            if c.use_brier:
                loss = brier_loss(probs, lbl) + c.ce_aux_weight * F.cross_entropy(
                    logits_f.unsqueeze(0), lbl_t.unsqueeze(0)
                )
            else:
                loss = F.cross_entropy(logits_f.unsqueeze(0), lbl_t.unsqueeze(0))

            if kind == "new" and c.use_s2_distill and "teacher_probs" in rec:
                tp = torch.tensor(rec["teacher_probs"], device=device, dtype=torch.float32)
                onehot = torch.zeros_like(tp)
                onehot[lbl] = 1.0
                target_dist = c.s2_outcome_blend * onehot + (1.0 - c.s2_outcome_blend) * tp
                target_dist = target_dist / target_dist.sum()
                loss = loss + c.alpha_s2 * F.kl_div(log_probs, target_dist, reduction="sum")

            if kind == "anchor" and c.use_der_kl and rec["id"] in old_probs_map:
                op = old_probs_map[rec["id"]].to(device)
                loss = loss + c.gamma_der * F.kl_div(log_probs, op, reduction="sum")

            loss = loss / c.grad_accum

        loss.backward()
        tot_loss += float(loss.item()) * c.grad_accum
        if (step + 1) % c.grad_accum == 0 or (step + 1) == len(items):
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

    return tot_loss / len(items)


def compile_stage(
    model: System1Encoder,
    tokenizer: Any,
    new_records: list[dict[str, Any]],
    history_pool: list[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    fast_channel: Optional[SemanticKernelFastChannel] = None,
    compile_cfg: Optional[CompileConfig] = None,
    encoder_cfg: Optional[EncoderConfig] = None,
    epochs: Optional[int] = None,
    oversample_cond_shift: bool = False,
) -> float:
    """Execute full DLEC slow compilation step: purge -> sample anchors -> cache -> train -> flush."""
    c = compile_cfg or CompileConfig()
    ec = encoder_cfg or EncoderConfig()

    active_pool = (
        purge_invalidated_records(history_pool) if c.purge_invalidated else list(history_pool)
    )
    anchors = (
        random.sample(active_pool, min(c.anchor_budget, len(active_pool))) if active_pool else []
    )
    old_probs = (
        cache_anchor_probs(
            model, tokenizer, anchors, device=ec.device, max_length=ec.max_length, use_bf16=ec.use_bf16
        )
        if (c.use_der_kl and anchors)
        else {}
    )

    train_batch = list(new_records)
    if oversample_cond_shift:
        train_batch = train_batch + [r for r in new_records if r.get("cond_shift")]

    n_ep = epochs if epochs is not None else c.stage_epochs
    last_loss = 0.0
    for _ in range(n_ep):
        last_loss = train_brier_epoch(
            model,
            tokenizer,
            train_batch,
            anchors,
            old_probs,
            optimizer,
            cfg=c,
            device=ec.device,
            max_length=ec.max_length,
            use_bf16=ec.use_bf16,
        )

    if c.flush_fast_after_compile and fast_channel is not None:
        fast_channel.flush()
    return last_loss


@torch.no_grad()
def evaluate_split(
    model: System1Encoder,
    tokenizer: Any,
    records: list[dict[str, Any]],
    fast_channel: Optional[SemanticKernelFastChannel] = None,
    temp: float = 1.0,
    device: str = "cuda:0",
    max_length: int = 256,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Evaluate System-1 accuracy, ECE, Brier score, latency, and per-sample predictions."""
    model.eval()
    probs_all: list[list[float]] = []
    labels_all: list[int] = []
    preds_all: list[int] = []
    logits_all: list[torch.Tensor] = []
    saved_preds: list[dict[str, Any]] = []
    brier_sum = 0.0
    lats: list[float] = []
    amp_enabled = use_bf16 and str(device).startswith("cuda")

    for rec in records:
        ids, mask, lbl = encode_candidate_record(rec, tokenizer, max_length=max_length)
        ids, mask = ids.to(device), mask.to(device)
        t0 = time.time()
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.bfloat16):
            logits, embs = model.forward_candidates(ids, mask)
        logits_f = logits.float()
        if fast_channel is not None and fast_channel.entries:
            logits_f = logits_f + fast_channel.compute_delta(embs[0], len(logits_f))
        probs = F.softmax(logits_f / temp, dim=-1)
        lats.append((time.time() - t0) * 1000.0)

        p_list = probs.cpu().tolist()
        pred = int(torch.argmax(probs).item())
        probs_all.append(p_list)
        labels_all.append(lbl)
        preds_all.append(pred)
        logits_all.append(logits_f.cpu())
        brier_sum += float(brier_loss(probs, lbl).item())
        saved_preds.append(
            {
                "id": rec["id"],
                "label": lbl,
                "pred": pred,
                "conf": float(max(p_list)),
                "cond_shift": bool(rec.get("cond_shift", False)),
            }
        )

    n = max(1, len(labels_all))
    return {
        "acc": 100.0 * sum(int(p == l) for p, l in zip(preds_all, labels_all)) / n,
        "ece": compute_ece(probs_all, labels_all),
        "brier": brier_sum / n,
        "latency_ms": sum(lats) / n,
        "preds": saved_preds,
        "logits_all": logits_all,
        "labels_all": labels_all,
    }
