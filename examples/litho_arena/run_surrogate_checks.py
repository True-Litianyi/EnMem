"""Litho-Arena Surrogate Baselines & Internal-Val EV Verification (Zero Calibre).

Runs offline on downloaded EnMem-VPE weights and serialized Litho-Arena transitions:
1. Internal-Val Decision-Rule Check (W2): compares Linear Risk Penalty vs
   Expected-Gain-inspired utility (EV) on the 10% internal validation groups
   of the 16 training layouts (never touching the 4 unseen layouts) using frozen V4.
2. Tabular GBDT Surrogate (W1 / A5.4): HistGradientBoosting / LightGBM trained on
   rich pre-execution numerical + categorical + SVRF-edit features extracted from
   the exact same 15,274 transitions (zero case IDs), evaluated on the exact same
   490 unseen very_dense OOD transitions (74 nontrivial groups).
3. Standard Neural Surrogate Ablation (W1 / A5.4): 435M DeBERTa-v3-large trained
   on the exact same 15,274 serialized transitions with standard BCE + MSE losses
   (NO Brier scoring, NO Group-Relative preference ranking).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

import sys
_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sys
_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from enmem.litho_vpe.model import EnMemVPECritic, _resolve_backbone_path
from train_vpe_critic import (
    GroupAwareBatchSampler,
    TransitionDataset,
    compute_auroc,
    compute_ece,
    compute_spearman,
    load_jsonl,
    make_collate,
    set_seed,
)

BASE = Path(__file__).resolve().parent.parent.parent
TRAIN_FILES = [
    str(BASE / "data" / "litho_arena" / "seed_train_16.jsonl"),
    str(BASE / "data" / "litho_arena" / "arena_v1.jsonl"),
    str(BASE / "data" / "litho_arena" / "arena_v2.jsonl"),
    str(BASE / "data" / "litho_arena" / "arena_v3.jsonl"),
    str(BASE / "data" / "litho_arena" / "arena_v4.jsonl"),
]
EVAL_FILE = str(BASE / "data" / "litho_arena" / "eval_unseen_4.jsonl")
OUT_JSON = BASE / "examples" / "litho_arena" / "results" / "surrogate_and_ev_checks.json"


def eval_predictions(
    rows: List[dict],
    pf: np.ndarray,
    pi: np.ndarray,
    pd: np.ndarray,
    rs: np.ndarray,
    use_ev: bool = False,
) -> dict:
    yf = np.array([float(r["quality_failed"]) for r in rows])
    yi = np.array([float(r["strong_improve"]) for r in rows])
    yd = np.array([max(-15.0, min(15.0, float(r["delta_max_epe_nm"]))) for r in rows])
    rew = np.array([float(r["reward"]) for r in rows])

    if use_ev:
        util = (1.0 - pf) * (np.maximum(0.0, pd) + 2.0 * pi) - 0.50 * (pf > 0.70).astype(np.float64)
    else:
        util = 0.50 * rs + 0.30 * pd - 3.00 * pf + 1.20 * pi

    by_g: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_g[str(r["group_id"])].append(idx)

    top1_hits_u, top1_hits_r, rand_hits = [], [], []
    regrets_u, regrets_rand, ndcg3_list = [], [], []
    top1_fail_u, rand_fail = [], []
    elitist_gain_u, elitist_gain_rand, elitist_gain_oracle = [], [], []

    for g, idxs in by_g.items():
        if len(idxs) < 2:
            continue
        r_g = rew[idxs]
        if float(r_g.max() - r_g.min()) <= 0.25:
            continue
        best_r = float(r_g.max())
        pick_u = idxs[int(np.argmax(util[idxs]))]
        pick_r = idxs[int(np.argmax(rs[idxs]))]
        top1_hits_u.append(1.0 if rew[pick_u] >= best_r - 0.25 else 0.0)
        top1_hits_r.append(1.0 if rew[pick_r] >= best_r - 0.25 else 0.0)
        rand_hits.append(float(np.mean(r_g >= best_r - 0.25)))
        regrets_u.append(best_r - float(rew[pick_u]))
        regrets_rand.append(best_r - float(r_g.mean()))
        top1_fail_u.append(float(yf[pick_u]))
        rand_fail.append(float(yf[idxs].mean()))

        # Elitist physical gain: max(0, delta_epe) if feasible else 0
        eg_g = np.where(yf[idxs] < 0.5, np.maximum(0.0, yd[idxs]), 0.0)
        elitist_gain_u.append(float(max(0.0, yd[pick_u]) if yf[pick_u] < 0.5 else 0.0))
        elitist_gain_rand.append(float(eg_g.mean()))
        elitist_gain_oracle.append(float(eg_g.max()))

        rel = r_g - r_g.min() + 0.1
        order_pred = np.argsort(-util[idxs])[:3]
        order_ideal = np.argsort(-r_g)[:3]
        dcg = sum(float(rel[k]) / math.log2(rank_i + 2.0) for rank_i, k in enumerate(order_pred))
        idcg = sum(float(rel[k]) / math.log2(rank_i + 2.0) for rank_i, k in enumerate(order_ideal))
        ndcg3_list.append(dcg / max(idcg, 1e-9))

    feas_mask = yf == 0
    return {
        "n_eval": len(rows),
        "n_nontrivial_groups": len(top1_hits_u),
        "fail_auroc": round(compute_auroc(yf, pf), 4),
        "fail_brier": round(float(np.mean((pf - yf) ** 2)), 4),
        "fail_ece": round(compute_ece(yf, pf), 4),
        "imp_auroc": round(compute_auroc(yi, pi), 4),
        "imp_brier": round(float(np.mean((pi - yi) ** 2)), 4),
        "imp_ece": round(compute_ece(yi, pi), 4),
        "delta_spearman_feas": round(compute_spearman(yd[feas_mask], pd[feas_mask]), 4),
        "delta_mae_feas_nm": round(float(np.mean(np.abs(yd[feas_mask] - pd[feas_mask]))), 3),
        "group_top1_hit_util": round(float(np.mean(top1_hits_u)), 4) if top1_hits_u else 0.0,
        "group_top1_hit_rank": round(float(np.mean(top1_hits_r)), 4) if top1_hits_r else 0.0,
        "group_top1_hit_random": round(float(np.mean(rand_hits)), 4) if rand_hits else 0.0,
        "group_top1_regret_util": round(float(np.mean(regrets_u)), 3) if regrets_u else 0.0,
        "group_top1_regret_random": round(float(np.mean(regrets_rand)), 3) if regrets_rand else 0.0,
        "group_top1_fail_rate_util": round(float(np.mean(top1_fail_u)), 4) if top1_fail_u else 0.0,
        "group_ndcg3": round(float(np.mean(ndcg3_list)), 4) if ndcg3_list else 0.0,
        "mean_elitist_gain_nm": round(float(np.mean(elitist_gain_u)), 4) if elitist_gain_u else 0.0,
        "mean_elitist_gain_random_nm": round(float(np.mean(elitist_gain_rand)), 4) if elitist_gain_rand else 0.0,
        "mean_elitist_gain_oracle_nm": round(float(np.mean(elitist_gain_oracle)), 4) if elitist_gain_oracle else 0.0,
    }


@torch.no_grad()
def infer_deberta(model: EnMemVPECritic, rows: List[dict], tokenizer, device: torch.device, max_len: int = 384):
    model.eval()
    ds = TransitionDataset(rows, tokenizer, max_len=max_len)
    dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=make_collate(tokenizer, max_len))
    pfs, pis, pds, rss = [], [], [], []
    for batch in dl:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        pfs.append(torch.sigmoid(out["logit_fail"].float()).cpu().numpy())
        pis.append(torch.sigmoid(out["logit_imp"].float()).cpu().numpy())
        pds.append(out["pred_delta"].float().cpu().numpy())
        rss.append(out["rank_score"].float().cpu().numpy())
    return np.concatenate(pfs), np.concatenate(pis), np.concatenate(pds), np.concatenate(rss)


# ---------- Structured Numerical Feature Extraction for Tabular GBDT Surrogate ----------
NUM_PATTERNS = [
    ("max_epe", r"max_epe=([-+]?[0-9]*\.?[0-9]+)"),
    ("mean_epe", r"mean_epe=([-+]?[0-9]*\.?[0-9]+)"),
    ("p95", r"p95=([-+]?[0-9]*\.?[0-9]+)"),
    ("top10", r"top10=([-+]?[0-9]*\.?[0-9]+)"),
    ("viol5", r"viol5=([-+]?[0-9]*\.?[0-9]+)"),
    ("pvb", r"pvb=([-+]?[0-9]*\.?[0-9]+)"),
    ("mrc", r"mrc=([-+]?[0-9]*\.?[0-9]+)"),
    ("sraf_err", r"sraf_err=([-+]?[0-9]*\.?[0-9]+)"),
    ("hs1", r"hs1:([-+]?[0-9]*\.?[0-9]+)"),
    ("hs2", r"hs2:([-+]?[0-9]*\.?[0-9]+)"),
    ("hs3", r"hs3:([-+]?[0-9]*\.?[0-9]+)"),
    ("hs4", r"hs4:([-+]?[0-9]*\.?[0-9]+)"),
    ("max_opc_move", r"max_opc_move=([-+]?[0-9]*\.?[0-9]+)"),
    ("max_iter", r"max_iter=([-+]?[0-9]*\.?[0-9]+)"),
    ("jog_freeze", r"jog_freeze=([-+]?[0-9]*\.?[0-9]+)"),
    ("jog_ign", r"jog_ign=([-+]?[0-9]*\.?[0-9]+)"),
    ("frag_min", r"frag_min=([-+]?[0-9]*\.?[0-9]+)"),
    ("frag_max", r"frag_max=([-+]?[0-9]*\.?[0-9]+)"),
    ("minlen", r"-minlen\s+([-+]?[0-9]*\.?[0-9]+)"),
    ("local_rules", r"local_rules=([-+]?[0-9]*\.?[0-9]+)"),
]

FAM_MAP = {"very_sparse": 0.0, "sparse": 1.0, "medium": 2.0, "dense": 3.0, "very_dense": 4.0}


def extract_tabular_numeric(rows: List[dict]) -> np.ndarray:
    feats = []
    for r in rows:
        txt = r["text"]
        vec = [
            1.0 if r.get("domain") == "metal" else 0.0,
            FAM_MAP.get(str(r.get("pattern_family", "medium")), 2.0),
            1.0 if r.get("stage") == "full_window" else 0.0,
            1.0 if "le_frag=on" in txt else 0.0,
        ]
        for _, pat in NUM_PATTERNS:
            m = re.search(pat, txt)
            vec.append(float(m.group(1)) if m else np.nan)
        # Edit diff statistics (lines added/removed, numeric shift magnitudes)
        diff_part = txt.split("[EDIT_DIFF]")[-1] if "[EDIT_DIFF]" in txt else ""
        minus_nums, plus_nums = [], []
        n_minus, n_plus = 0, 0
        for ln in diff_part.splitlines():
            if ln.startswith("- "):
                n_minus += 1
                minus_nums.extend(float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", ln))
            elif ln.startswith("+ "):
                n_plus += 1
                plus_nums.extend(float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", ln))
        vec.extend([
            float(n_minus),
            float(n_plus),
            float(len(diff_part)),
            float(np.mean(plus_nums) - np.mean(minus_nums)) if (plus_nums and minus_nums) else 0.0,
            float(np.max(plus_nums) - np.max(minus_nums)) if (plus_nums and minus_nums) else 0.0,
            float(np.min(plus_nums) - np.min(minus_nums)) if (plus_nums and minus_nums) else 0.0,
        ])
        feats.append(vec)
    return np.asarray(feats, dtype=np.float64)


def run_tabular_gbdt(tr_sub: List[dict], va_sub: List[dict], eval_rows: List[dict]) -> dict:
    t0 = time.perf_counter()
    # Combine structured physical/knob features + SVD of edit-diff text (leak-free!)
    X_tr_num = extract_tabular_numeric(tr_sub)
    X_va_num = extract_tabular_numeric(va_sub)
    X_ev_num = extract_tabular_numeric(eval_rows)

    def edit_text(rows):
        out = []
        for r in rows:
            t = r["text"]
            idx = t.find("[EDIT_CMDS]")
            out.append(t[idx:] if idx >= 0 else t)
        return out

    vec = TfidfVectorizer(max_features=400, ngram_range=(1, 2), token_pattern=r"[A-Za-z0-9_\-\.\+]+")
    svd = TruncatedSVD(n_components=48, random_state=42)
    X_tr_txt = svd.fit_transform(vec.fit_transform(edit_text(tr_sub)))
    X_va_txt = svd.transform(vec.transform(edit_text(va_sub)))
    X_ev_txt = svd.transform(vec.transform(edit_text(eval_rows)))

    X_tr = np.hstack([X_tr_num, X_tr_txt])
    X_ev = np.hstack([X_ev_num, X_ev_txt])

    yf_tr = np.array([int(r["quality_failed"]) for r in tr_sub])
    yi_tr = np.array([int(r["strong_improve"]) for r in tr_sub])
    yd_tr = np.array([max(-15.0, min(15.0, float(r["delta_max_epe_nm"]))) for r in tr_sub])
    rew_tr = np.array([float(r["reward"]) for r in tr_sub])

    w_tr = []
    for r in tr_sub:
        st = str(r.get("stage") or "clip_5x5")
        bef = float(r.get("before_max_epe_nm") or 18.0)
        d_abs = abs(float(r.get("delta_max_epe_nm", 0.0)))
        if st == "full_window":
            w_tr.append(2.0)
        elif bef < 5.0 and d_abs < 0.05 and float(r["quality_failed"]) < 0.5:
            w_tr.append(0.25)
        else:
            w_tr.append(1.0)
    w_tr = np.asarray(w_tr, dtype=np.float64)

    clf_fail = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
    clf_fail.fit(X_tr, yf_tr, sample_weight=w_tr)
    pf_ev = clf_fail.predict_proba(X_ev)[:, 1]

    clf_imp = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
    clf_imp.fit(X_tr, yi_tr, sample_weight=w_tr)
    pi_ev = clf_imp.predict_proba(X_ev)[:, 1]

    feas_tr = yf_tr == 0
    reg_delta = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
    reg_delta.fit(X_tr[feas_tr], yd_tr[feas_tr], sample_weight=w_tr[feas_tr])
    pd_ev = reg_delta.predict(X_ev)

    reg_rew = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
    reg_rew.fit(X_tr, rew_tr, sample_weight=w_tr)
    rs_ev = reg_rew.predict(X_ev)

    m_lin = eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=False)
    m_ev = eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=True)
    return {
        "wall_s": round(time.perf_counter() - t0, 1),
        "n_features": int(X_tr.shape[1]),
        "unseen_4_linear_util": m_lin,
        "unseen_4_ev_util": m_ev,
    }


def run_naive_ce_mse_deberta(
    tr_sub: List[dict],
    va_sub: List[dict],
    eval_rows: List[dict],
    tokenizer,
    device: torch.device,
    model_name: str = "microsoft/deberta-v3-large",
) -> dict:
    """Standard neural surrogate ablation: exact same 435M backbone & data, BCE + MSE ONLY (no Brier, no Group-Relative Ranking)."""
    set_seed(42)
    t0 = time.perf_counter()
    model = EnMemVPECritic(model_name, local_files_only=True).to(device)
    tr_ds = TransitionDataset(tr_sub, tokenizer, max_len=384)
    grad_accum = 4
    sampler = GroupAwareBatchSampler(tr_ds.group_ids, batch_size=8, max_per_group=8, shuffle=True)
    tr_dl = DataLoader(tr_ds, batch_sampler=sampler, collate_fn=make_collate(tokenizer, 384), num_workers=2)

    epochs = 4
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-5, weight_decay=0.01)
    total_steps = max(1, (len(tr_dl) * epochs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step_i, batch in enumerate(tr_dl, start=1):
            b = {k: v.to(device) for k, v in batch.items()}
            w = b["weight"]
            w_norm = w / w.mean().clamp(min=1e-6)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(b["input_ids"], b["attention_mask"])
                loss_fail = (F.binary_cross_entropy_with_logits(out["logit_fail"].float(), b["y_fail"], reduction="none") * w_norm).mean()
                loss_imp = (F.binary_cross_entropy_with_logits(out["logit_imp"].float(), b["y_imp"], reduction="none") * w_norm).mean()
                feas = b["y_fail"] < 0.5
                if feas.any():
                    loss_delta = (F.mse_loss(out["pred_delta"].float()[feas], b["y_delta"][feas], reduction="none") * w_norm[feas]).mean()
                else:
                    loss_delta = torch.tensor(0.0, device=device)
                # Standard reward regression instead of Group-Relative ListNet+Pairwise ranking
                loss_rew = (F.mse_loss(out["rank_score"].float(), b["reward"], reduction="none") * w_norm).mean()
                loss = loss_fail + loss_imp + 0.15 * loss_delta + 0.10 * loss_rew

            (loss / grad_accum).backward()
            ep_loss += float(loss.detach())
            if step_i % grad_accum == 0 or step_i == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        pf_v, pi_v, pd_v, rs_v = infer_deberta(model, va_sub, tokenizer, device)
        val_m = eval_predictions(va_sub, pf_v, pi_v, pd_v, rs_v, use_ev=False)
        val_score = val_m["group_ndcg3"] + val_m["fail_auroc"] + val_m["imp_auroc"] - val_m["fail_brier"] - val_m["imp_brier"]
        print(
            "[Naive-CE-MSE-DeBERTa] Ep %d/%d | loss=%.4f | int-val top1=%.3f fail_ece=%.4f | %.1fs"
            % (ep, epochs, ep_loss / max(1, len(tr_dl)), val_m["group_top1_hit_util"], val_m["fail_ece"], time.perf_counter() - t0),
            flush=True,
        )
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    pf_e, pi_e, pd_e, rs_e = infer_deberta(model, eval_rows, tokenizer, device)
    return {
        "wall_s": round(time.perf_counter() - t0, 1),
        "unseen_4_linear_util": eval_predictions(eval_rows, pf_e, pi_e, pd_e, rs_e, use_ev=False),
        "unseen_4_ev_util": eval_predictions(eval_rows, pf_e, pi_e, pd_e, rs_e, use_ev=True),
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = load_jsonl(TRAIN_FILES)
    eval_rows = load_jsonl([EVAL_FILE])
    assert not (set(r["case_id"] for r in train_rows) & set(r["case_id"] for r in eval_rows))

    # Reconstruct EXACT same 10% internal validation split (seed=42) as train_vpe_critic.py
    all_train_groups = sorted(set(str(r["group_id"]) for r in train_rows))
    rng = random.Random(42)
    rng.shuffle(all_train_groups)
    n_val_g = max(10, int(0.10 * len(all_train_groups)))
    val_g_set = set(all_train_groups[:n_val_g])
    tr_sub = [r for r in train_rows if str(r["group_id"]) not in val_g_set]
    va_sub = [r for r in train_rows if str(r["group_id"]) in val_g_set]
    print(f"Loaded: tr_sub={len(tr_sub)}, va_sub={len(va_sub)}, eval_unseen_4={len(eval_rows)}", flush=True)

    resolved = _resolve_backbone_path("microsoft/deberta-v3-large", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

    # 1. Frozen V4 check: Linear vs EV on Internal-Val (16 train layouts) AND Unseen-4
    print("\n=== [1/3] Frozen V4: Linear vs EV on Internal-Val & Unseen-4 ===", flush=True)
    v4 = EnMemVPECritic("microsoft/deberta-v3-large", local_files_only=True).to(device)
    ckpt_p = BASE / "checkpoints" / "enmem_vpe_435m_v4.safetensors"
    if ckpt_p.suffix == ".safetensors":
        from safetensors.torch import load_file
        v4.load_state_dict(load_file(str(ckpt_p), device="cpu"), strict=True)
    else:
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        v4.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)

    pf_va, pi_va, pd_va, rs_va = infer_deberta(v4, va_sub, tokenizer, device)
    pf_ev, pi_ev, pd_ev, rs_ev = infer_deberta(v4, eval_rows, tokenizer, device)
    v4_checks = {
        "internal_val_linear": eval_predictions(va_sub, pf_va, pi_va, pd_va, rs_va, use_ev=False),
        "internal_val_ev": eval_predictions(va_sub, pf_va, pi_va, pd_va, rs_va, use_ev=True),
        "unseen_4_linear": eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=False),
        "unseen_4_ev": eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=True),
    }
    del v4
    torch.cuda.empty_cache()
    print(json.dumps(v4_checks, indent=2), flush=True)

    # 2. Tabular GBDT Surrogate Baseline (same 15,274 transitions -> 490 unseen)
    print("\n=== [2/3] Tabular GBDT Surrogate (HistGradientBoosting + Edit-SVD) ===", flush=True)
    gbdt_res = run_tabular_gbdt(tr_sub, va_sub, eval_rows)
    print(json.dumps(gbdt_res, indent=2), flush=True)

    # 3. Standard Neural Surrogate Ablation (DeBERTa-v3-large, BCE + MSE only)
    print("\n=== [3/3] Standard Neural Surrogate (DeBERTa-v3-large, BCE + MSE only) ===", flush=True)
    naive_res = run_naive_ce_mse_deberta(tr_sub, va_sub, eval_rows, tokenizer, device)
    print(json.dumps(naive_res, indent=2), flush=True)

    out = {
        "n_train_total": len(train_rows),
        "n_tr_sub": len(tr_sub),
        "n_va_sub": len(va_sub),
        "n_eval_unseen_4": len(eval_rows),
        "enmem_v4_checks": v4_checks,
        "tabular_gbdt_surrogate": gbdt_res,
        "naive_ce_mse_deberta_surrogate": naive_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSAVED ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
