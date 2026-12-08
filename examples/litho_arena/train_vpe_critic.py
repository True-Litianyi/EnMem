"""EnMem-VPE Multi-Head Brier + Group-Relative Critic Trainer (435M DeBERTa-v3-large)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from enmem.litho_vpe.model import EnMemVPECritic, _resolve_backbone_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for val_idx in np.where(counts > 1)[0]:
            mask = inv == val_idx
            ranks[mask] = ranks[mask].mean()
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


class TransitionDataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer, max_len: int = 384):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        # Pre-map group_id to integer
        gmap: Dict[str, int] = {}
        self.group_ids: List[int] = []
        for r in rows:
            gid = str(r.get("group_id") or r.get("case_id") or "g0")
            if gid not in gmap:
                gmap[gid] = len(gmap)
            self.group_ids.append(gmap[gid])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        d_raw = float(r.get("delta_max_epe_nm", 0.0))
        d_clamped = max(-15.0, min(15.0, d_raw))
        stage = str(r.get("stage") or "clip_5x5")
        bef = float(r.get("before_max_epe_nm") or 18.0)
        d_abs = abs(d_raw)
        if stage == "full_window":
            default_w = 2.0
        elif bef < 5.0 and d_abs < 0.05 and float(r["quality_failed"]) < 0.5:
            # Down-weight saturated physical-floor plateau rows so delta/calibration stay sharp!
            default_w = 0.25
        else:
            default_w = 1.0
        return {
            "text": r["text"],
            "y_fail": float(r["quality_failed"]),
            "y_imp": float(r["strong_improve"]),
            "y_delta": d_clamped,
            "reward": float(r["reward"]),
            "group_int": self.group_ids[idx],
            "weight": float(r.get("sample_weight", default_w)),
        }


class GroupAwareBatchSampler(Sampler):
    """Packs same-state candidate groups together so GRPO group-relative loss is dense & low-variance."""

    def __init__(self, group_ids: List[int], batch_size: int = 16, max_per_group: int = 8, shuffle: bool = True):
        self.batch_size = batch_size
        self.max_per_group = max_per_group
        self.shuffle = shuffle
        by_g: Dict[int, List[int]] = defaultdict(list)
        for idx, g in enumerate(group_ids):
            by_g[g].append(idx)
        self.groups = list(by_g.values())

    def __iter__(self):
        chunks = []
        for idxs in self.groups:
            idxs_copy = list(idxs)
            if self.shuffle:
                random.shuffle(idxs_copy)
            for i in range(0, len(idxs_copy), self.max_per_group):
                chunks.append(idxs_copy[i : i + self.max_per_group])
        if self.shuffle:
            random.shuffle(chunks)
        cur: List[int] = []
        for ch in chunks:
            if cur and len(cur) + len(ch) > self.batch_size:
                yield cur
                cur = []
            cur.extend(ch)
            if len(cur) >= self.batch_size:
                yield cur[: self.batch_size]
                cur = cur[self.batch_size :]
        if cur:
            yield cur

    def __len__(self) -> int:
        total = sum(len(g) for g in self.groups)
        return max(1, (total + self.batch_size - 1) // self.batch_size)


def make_collate(tokenizer, max_len: int):
    def _collate(batch: List[dict]) -> dict:
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "y_fail": torch.tensor([b["y_fail"] for b in batch], dtype=torch.float32),
            "y_imp": torch.tensor([b["y_imp"] for b in batch], dtype=torch.float32),
            "y_delta": torch.tensor([b["y_delta"] for b in batch], dtype=torch.float32),
            "reward": torch.tensor([b["reward"] for b in batch], dtype=torch.float32),
            "group_int": torch.tensor([b["group_int"] for b in batch], dtype=torch.long),
            "weight": torch.tensor([b["weight"] for b in batch], dtype=torch.float32),
        }

    return _collate


def compute_enmem_vpe_loss(
    out: Dict[str, torch.Tensor],
    batch: dict,
    grpo_weight: float = 0.6,
    delta_weight: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    w = batch["weight"]
    w_norm = w / w.mean().clamp(min=1e-6)

    # 1. EnMem Strict Proper Scoring Rule (Brier Score) on fail & strong_improve
    p_fail = torch.sigmoid(out["logit_fail"].float())
    p_imp = torch.sigmoid(out["logit_imp"].float())
    loss_brier_fail = ((p_fail - batch["y_fail"]) ** 2 * w_norm).mean()
    loss_brier_imp = ((p_imp - batch["y_imp"]) ** 2 * w_norm).mean()

    # Tiny BCE stabilization (0.1x) for smooth gradients far from 0.5 while keeping Brier dominant
    loss_bce_aux = 0.1 * (
        F.binary_cross_entropy_with_logits(out["logit_fail"].float(), batch["y_fail"], reduction="none") * w_norm
    ).mean() + 0.1 * (
        F.binary_cross_entropy_with_logits(out["logit_imp"].float(), batch["y_imp"], reduction="none") * w_norm
    ).mean()

    # 2. Delta-MaxEPE regression strictly on feasible edits (keeps head_delta pure & sharp!)
    pred_delta = out["pred_delta"].float()
    feas_mask = batch["y_fail"] < 0.5
    if feas_mask.any():
        loss_delta = (
            F.smooth_l1_loss(pred_delta[feas_mask], batch["y_delta"][feas_mask], beta=0.75, reduction="none")
            * w_norm[feas_mask]
        ).mean()
    else:
        loss_delta = torch.tensor(0.0, device=pred_delta.device)

    # 3. GRPO-style Group-Relative Advantage ListNet + Pairwise Margin Loss on rank_score
    rank_s = out["rank_score"].float()
    rewards = batch["reward"]
    gids = batch["group_int"]
    uniq_g = torch.unique(gids)
    grp_losses = []
    for g in uniq_g:
        idx = torch.where(gids == g)[0]
        if len(idx) < 2:
            continue
        r_g = rewards[idx]
        if float(r_g.max() - r_g.min()) < 0.25:
            continue
        s_g = rank_s[idx]
        # GRPO group-relative advantage
        adv = (r_g - r_g.mean()) / (r_g.std(unbiased=False) + 0.15)
        target_p = F.softmax(adv / 0.75, dim=0)
        log_pred_p = F.log_softmax(s_g, dim=0)
        listnet = -(target_p * log_pred_p).sum()

        # Pairwise soft-margin over meaningfully distinct pairs in the same state
        diff_r = r_g.unsqueeze(1) - r_g.unsqueeze(0)
        diff_s = s_g.unsqueeze(1) - s_g.unsqueeze(0)
        mask = diff_r > 0.25
        if mask.any():
            pw_w = (diff_r[mask] / 2.0).clamp(min=0.25, max=2.5)
            pw_loss = (F.softplus(-diff_s[mask]) * pw_w).mean()
        else:
            pw_loss = torch.tensor(0.0, device=rank_s.device)
        grp_losses.append(0.5 * listnet + 0.5 * pw_loss)

    if grp_losses:
        loss_grpo = torch.stack(grp_losses).mean()
    else:
        # Fallback cross-batch pairwise supervision when a batch has only singletons
        diff_r = rewards.unsqueeze(1) - rewards.unsqueeze(0)
        diff_s = rank_s.unsqueeze(1) - rank_s.unsqueeze(0)
        mask = diff_r > 1.0
        loss_grpo = 0.25 * F.softplus(-diff_s[mask]).mean() if mask.any() else torch.tensor(0.0, device=rank_s.device)

    total = loss_brier_fail + loss_brier_imp + loss_bce_aux + delta_weight * loss_delta + grpo_weight * loss_grpo
    parts = {
        "brier_fail": float(loss_brier_fail.detach()),
        "brier_imp": float(loss_brier_imp.detach()),
        "delta": float(loss_delta.detach()),
        "grpo": float(loss_grpo.detach()),
        "total": float(total.detach()),
    }
    return total, parts


@torch.no_grad()
def evaluate_unseen(
    model: EnMemVPECritic,
    rows: List[dict],
    tokenizer,
    device: torch.device,
    max_len: int = 384,
    batch_size: int = 32,
) -> dict:
    model.eval()
    ds = TransitionDataset(rows, tokenizer, max_len=max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer, max_len))

    p_fails, p_imps, pred_deltas, rank_scores = [], [], [], []
    for batch in dl:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        p_fails.append(torch.sigmoid(out["logit_fail"].float()).cpu().numpy())
        p_imps.append(torch.sigmoid(out["logit_imp"].float()).cpu().numpy())
        pred_deltas.append(out["pred_delta"].float().cpu().numpy())
        rank_scores.append(out["rank_score"].float().cpu().numpy())

    pf = np.concatenate(p_fails)
    pi = np.concatenate(p_imps)
    pd = np.concatenate(pred_deltas)
    rs = np.concatenate(rank_scores)

    yf = np.array([float(r["quality_failed"]) for r in rows])
    yi = np.array([float(r["strong_improve"]) for r in rows])
    yd = np.array([max(-15.0, min(15.0, float(r["delta_max_epe_nm"]))) for r in rows])
    rew = np.array([float(r["reward"]) for r in rows])

    # Composite calibrated utility used in live selection
    util = 0.50 * rs + 0.30 * pd - 3.00 * pf + 1.20 * pi

    # Within-state group ranking metrics on nontrivial unseen groups
    by_g: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_g[str(r["group_id"])].append(idx)

    top1_hits_util, top1_hits_rank, rand_hits = [], [], []
    regrets_util, regrets_rand, ndcg3_list = [], [], []
    top1_fail_util, rand_fail = [], []

    for g, idxs in by_g.items():
        if len(idxs) < 2:
            continue
        r_g = rew[idxs]
        if float(r_g.max() - r_g.min()) <= 0.25:
            continue
        best_r = float(r_g.max())
        # Utility pick
        pick_u = idxs[int(np.argmax(util[idxs]))]
        pick_r = idxs[int(np.argmax(rs[idxs]))]
        top1_hits_util.append(1.0 if rew[pick_u] >= best_r - 0.25 else 0.0)
        top1_hits_rank.append(1.0 if rew[pick_r] >= best_r - 0.25 else 0.0)
        rand_hits.append(float(np.mean(r_g >= best_r - 0.25)))
        regrets_util.append(best_r - float(rew[pick_u]))
        regrets_rand.append(best_r - float(r_g.mean()))
        top1_fail_util.append(float(yf[pick_u]))
        rand_fail.append(float(yf[idxs].mean()))

        # NDCG@3
        rel = r_g - r_g.min() + 0.1
        order_pred = np.argsort(-util[idxs])[:3]
        order_ideal = np.argsort(-r_g)[:3]
        dcg = sum(float(rel[k]) / math.log2(rank_i + 2.0) for rank_i, k in enumerate(order_pred))
        idcg = sum(float(rel[k]) / math.log2(rank_i + 2.0) for rank_i, k in enumerate(order_ideal))
        ndcg3_list.append(dcg / max(idcg, 1e-9))

    feas_mask = yf == 0
    return {
        "n_eval": len(rows),
        "n_nontrivial_groups": len(top1_hits_util),
        "fail_auroc": round(compute_auroc(yf, pf), 4),
        "fail_brier": round(float(np.mean((pf - yf) ** 2)), 4),
        "fail_ece": round(compute_ece(yf, pf), 4),
        "imp_auroc": round(compute_auroc(yi, pi), 4),
        "imp_brier": round(float(np.mean((pi - yi) ** 2)), 4),
        "imp_ece": round(compute_ece(yi, pi), 4),
        "delta_spearman_all": round(compute_spearman(yd, pd), 4),
        "delta_spearman_feas": round(compute_spearman(yd[feas_mask], pd[feas_mask]), 4),
        "delta_mae_feas_nm": round(float(np.mean(np.abs(yd[feas_mask] - pd[feas_mask]))), 3),
        "util_spearman_reward": round(compute_spearman(rew, util), 4),
        "group_top1_hit_util": round(float(np.mean(top1_hits_util)), 4) if top1_hits_util else 0.0,
        "group_top1_hit_rank": round(float(np.mean(top1_hits_rank)), 4) if top1_hits_rank else 0.0,
        "group_top1_hit_random": round(float(np.mean(rand_hits)), 4) if rand_hits else 0.0,
        "group_top1_regret_util": round(float(np.mean(regrets_util)), 3) if regrets_util else 0.0,
        "group_top1_regret_random": round(float(np.mean(regrets_rand)), 3) if regrets_rand else 0.0,
        "group_top1_fail_rate_util": round(float(np.mean(top1_fail_util)), 4) if top1_fail_util else 0.0,
        "group_top1_fail_rate_random": round(float(np.mean(rand_fail)), 4) if rand_fail else 0.0,
        "group_ndcg3": round(float(np.mean(ndcg3_list)), 4) if ndcg3_list else 0.0,
    }


def load_jsonl(paths: List[str]) -> List[dict]:
    rows = []
    for p in paths:
        if not Path(p).exists():
            continue
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_files", nargs="+", required=True)
    ap.add_argument("--eval_file", required=True)
    ap.add_argument("--out_ckpt", required=True)
    ap.add_argument("--out_metrics", required=True)
    ap.add_argument("--tag", default="V0")
    ap.add_argument("--model_name", default="microsoft/deberta-v3-large")
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-hub-download", action="store_true")
    ap.add_argument("--arena_hours", type=float, default=0.0)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[%s] Loading train data from %s" % (args.tag, args.train_files), flush=True)
    train_rows = load_jsonl(args.train_files)
    eval_rows = load_jsonl([args.eval_file])

    # Double-check zero leakage against eval_unseen_4
    eval_cases = set(r["case_id"] for r in eval_rows)
    train_cases = set(r["case_id"] for r in train_rows)
    leak = train_cases & eval_cases
    assert not leak, "LEAKAGE DETECTED BETWEEN TRAIN AND UNSEEN EVAL: %s" % leak

    # Split 10% of train groups into internal validation for early checkpoint selection (NEVER select on eval_unseen_4!)
    all_train_groups = sorted(set(str(r["group_id"]) for r in train_rows))
    rng = random.Random(args.seed)
    rng.shuffle(all_train_groups)
    n_val_g = max(10, int(0.10 * len(all_train_groups)))
    val_g_set = set(all_train_groups[:n_val_g])
    tr_sub = [r for r in train_rows if str(r["group_id"]) not in val_g_set]
    va_sub = [r for r in train_rows if str(r["group_id"]) in val_g_set]

    print(
        "[%s] Train=%d (%d cases) | Internal-Val=%d | Locked-Unseen-Eval=%d (%d cases)"
        % (args.tag, len(tr_sub), len(train_cases), len(va_sub), len(eval_rows), len(eval_cases)),
        flush=True,
    )

    local_only = not args.allow_hub_download
    resolved = _resolve_backbone_path(args.model_name, local_files_only=local_only)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=local_only)
    model = EnMemVPECritic(resolved, local_files_only=local_only).to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        ip = Path(args.init_ckpt)
        if ip.suffix == ".safetensors":
            from safetensors.torch import load_file
            model.load_state_dict(load_file(str(ip), device="cpu"), strict=True)
        else:
            sd = torch.load(ip, map_location="cpu", weights_only=False)
            model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)
        print("[%s] Warm-started from %s" % (args.tag, args.init_ckpt), flush=True)

    tr_ds = TransitionDataset(tr_sub, tokenizer, max_len=args.max_len)
    sampler = GroupAwareBatchSampler(tr_ds.group_ids, batch_size=args.batch_size, max_per_group=8, shuffle=True)
    tr_dl = DataLoader(tr_ds, batch_sampler=sampler, collate_fn=make_collate(tokenizer, args.max_len), num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(tr_dl) * args.epochs) // args.grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val_score = -1e9
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_losses = defaultdict(float)
        steps = 0
        for step_i, batch in enumerate(tr_dl, start=1):
            batch_gpu = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(batch_gpu["input_ids"], batch_gpu["attention_mask"])
                loss, parts = compute_enmem_vpe_loss(out, batch_gpu)
            (loss / args.grad_accum).backward()
            for k, v in parts.items():
                ep_losses[k] += v
            steps += 1
            if step_i % args.grad_accum == 0 or step_i == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = evaluate_unseen(model, va_sub, tokenizer, device, max_len=args.max_len)
        # Model selection strictly on internal val (NEVER peeking at eval_unseen_4!)
        val_score = (
            val_m["group_ndcg3"]
            + val_m["fail_auroc"]
            + val_m["imp_auroc"]
            - val_m["fail_brier"]
            - val_m["imp_brier"]
        )
        print(
            "[%s] Ep %d/%d | loss=%.4f (bf=%.3f bi=%.3f d=%.3f grpo=%.3f) | "
            "int-val: ndcg3=%.3f top1=%.3f fail_auc=%.3f imp_auc=%.3f brier=%.3f/%.3f | %.1fs"
            % (
                args.tag,
                ep,
                args.epochs,
                ep_losses["total"] / max(1, steps),
                ep_losses["brier_fail"] / max(1, steps),
                ep_losses["brier_imp"] / max(1, steps),
                ep_losses["delta"] / max(1, steps),
                ep_losses["grpo"] / max(1, steps),
                val_m["group_ndcg3"],
                val_m["group_top1_hit_util"],
                val_m["fail_auroc"],
                val_m["imp_auroc"],
                val_m["fail_brier"],
                val_m["imp_brier"],
                time.perf_counter() - t0,
            ),
            flush=True,
        )
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    unseen_m = evaluate_unseen(model, eval_rows, tokenizer, device, max_len=args.max_len)
    print("\n[%s] LOCKED UNSEEN-4 (very_dense OOD) EVALUATION:" % args.tag, flush=True)
    print(json.dumps(unseen_m, indent=2), flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if out_p.suffix == ".safetensors":
        from safetensors.torch import save_file
        bf16_sd = {k: (v.to(torch.bfloat16).contiguous() if torch.is_floating_point(v) else v.contiguous()) for k, v in cpu_sd.items()}
        save_file(bf16_sd, str(out_p), metadata={"tag": str(args.tag), "model_name": str(args.model_name), "max_len": str(args.max_len)})
    else:
        torch.save(
            {
                "tag": args.tag,
                "model_name": args.model_name,
                "max_len": args.max_len,
                "train_rows": len(train_rows),
                "arena_hours": args.arena_hours,
                "unseen_metrics": unseen_m,
                "state_dict": cpu_sd,
            },
            out_p,
        )
    report = {
        "tag": args.tag,
        "arena_hours": args.arena_hours,
        "train_rows_total": len(train_rows),
        "train_files": args.train_files,
        "train_wall_s": round(time.perf_counter() - t0, 1),
        "unseen_4_metrics": unseen_m,
    }
    Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_metrics).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[%s] Saved checkpoint -> %s" % (args.tag, args.out_ckpt), flush=True)


if __name__ == "__main__":
    main()
