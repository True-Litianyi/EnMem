"""Proper scoring, calibration, and threshold-free selective gating metrics."""

from __future__ import annotations

from typing import Sequence

import torch


def brier_loss(probs: torch.Tensor, label_idx: int) -> torch.Tensor:
    """Multi-class strictly proper Brier loss ||p - e_{y*}||_2^2 in [0, 2]."""
    target = torch.zeros_like(probs)
    target[label_idx] = 1.0
    return torch.sum((probs - target) ** 2)


def compute_ece(
    probs_list: Sequence[Sequence[float]],
    labels_list: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Standard L1 Expected Calibration Error over max-probability predictions."""
    if not probs_list:
        return 0.0
    confs = [float(max(p)) for p in probs_list]
    preds = [int(max(range(len(p)), key=lambda i: p[i])) for p in probs_list]
    accs = [1.0 if pr == lb else 0.0 for pr, lb in zip(preds, labels_list)]
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if not idxs:
            continue
        bin_acc = sum(accs[i] for i in idxs) / len(idxs)
        bin_conf = sum(confs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_selective_auroc(scores: Sequence[float], correct_flags: Sequence[int]) -> float:
    """Threshold-free Mann-Whitney AUROC for discriminating correct vs erroneous predictions."""
    pos = [float(s) for s, c in zip(scores, correct_flags) if int(c) == 1]
    neg = [float(s) for s, c in zip(scores, correct_flags) if int(c) == 0]
    if not pos or not neg:
        return 100.0 if not neg else 50.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return 100.0 * wins / (len(pos) * len(neg))


def compute_aurc_and_coverage(
    scores: Sequence[float],
    correct_flags: Sequence[int],
    risk_target: float = 0.05,
    min_k: int = 10,
) -> dict[str, float | list[dict[str, float]]]:
    """Area Under Risk-Coverage Curve (AURC %) and max safe coverage at <= risk_target."""
    pairs = sorted(zip(scores, correct_flags), key=lambda x: -float(x[0]))
    n = len(pairs)
    if n == 0:
        return {"aurc_pct": 0.0, "cov_at_risk_pct": 0.0, "acc_at_80_pct": 0.0, "curve": []}

    errs = 0
    aurc = 0.0
    risks: list[float] = []
    covs: list[float] = []
    for k, (_, c) in enumerate(pairs, start=1):
        if int(c) == 0:
            errs += 1
        r = errs / k
        aurc += r
        risks.append(r)
        covs.append(k / n)
    aurc /= n

    start_k = min(min_k, n)
    cov_at_risk = 0.0
    for k in range(start_k, n + 1):
        if risks[k - 1] <= risk_target:
            cov_at_risk = covs[k - 1] * 100.0

    idx_80 = max(0, min(n - 1, int(0.80 * n) - 1))
    return {
        "aurc_pct": float(aurc * 100.0),
        "cov_at_risk_pct": float(cov_at_risk),
        "acc_at_80_pct": float(100.0 * (1.0 - risks[idx_80])),
        "curve": [{"cov": c * 100.0, "risk": r * 100.0} for c, r in zip(covs, risks)],
    }


def fit_refusal_vector_scaling(
    logits_list: Sequence[torch.Tensor],
    labels_list: Sequence[int],
    l2_reg: float = 1e-3,
    max_iter: int = 60,
) -> tuple[float, float, float, float]:
    """Fit refusal-vs-tool vector scaling (w_ref, w_tool, b_ref, b_tool) by minimizing NLL.

    Maps z'_0 = exp(a_ref) * z_0 + b_ref for the REFUSE class and z'_k = exp(a_tool) * z_k + b_tool
    for variable-K candidate tool classes (k >= 1).
    """
    if not logits_list:
        return (1.0, 1.0, 0.0, 0.0)
    raw_params = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    logits_f64 = [lg.detach().cpu().to(torch.float64) for lg in logits_list]
    labels_i = [int(lb) for lb in labels_list]
    opt = torch.optim.LBFGS([raw_params], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        w_ref = torch.exp(raw_params[0])
        w_tool = torch.exp(raw_params[1])
        b_ref = raw_params[2]
        b_tool = raw_params[3]
        nll = torch.zeros((), dtype=torch.float64)
        for lg, lb in zip(logits_f64, labels_i):
            z0 = w_ref * lg[:1] + b_ref
            zk = w_tool * lg[1:] + b_tool
            scaled = torch.cat([z0, zk], dim=0)
            nll = nll - torch.log_softmax(scaled, dim=-1)[lb]
        loss = nll / len(logits_f64) + l2_reg * torch.sum(raw_params ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (
            float(torch.exp(raw_params[0]).item()),
            float(torch.exp(raw_params[1]).item()),
            float(raw_params[2].item()),
            float(raw_params[3].item()),
        )


def apply_refusal_vector_scaling(
    logits_list: Sequence[torch.Tensor],
    params: tuple[float, float, float, float],
) -> list[list[float]]:
    """Apply fitted (w_ref, w_tool, b_ref, b_tool) affine logit calibration across candidates."""
    w_ref, w_tool, b_ref, b_tool = params
    calibrated: list[list[float]] = []
    for lg in logits_list:
        z = lg.detach().float().clone()
        z[0] = w_ref * z[0] + b_ref
        if z.numel() > 1:
            z[1:] = w_tool * z[1:] + b_tool
        calibrated.append(torch.softmax(z, dim=-1).tolist())
    return calibrated
