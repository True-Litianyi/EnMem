# EnMem-VPE-435M (`Litho-Arena`)

**IP-Preserving Black-Box Compiled OPC Experience Encoder for VPEvolve**

`EnMem-VPE-435M` is a lightweight (`435M` `DeBERTa-v3-large`) compiled black-box physical intuition encoder trained via **EnMem** (Brier Proper Scoring Rules + Continual Replay) on **Litho-Arena** self-play (7-way parallel Calibre `±2.0 µm` RDB Optical-Halo Clipping + TuRBO Local Trust-Region BO + `Qwen3.8-100B` Actor + Group-Relative Preference Ranking).

Mount it onto an empty-start VPEvolve workflow to score candidate SVRF recipe edits in `<20 ms` per batch on unseen `very_dense` FreePDK45 layouts—**without fine-tuning the 100B Actor and without placing plaintext experience cards or proprietary rules in prompts**.

> **Licensing Notice**: Commercial Calibre executables, `license.dat` files, and lithography optical process models are **not** included in this repository. Only open **FreePDK45** GDS layout windows (`1.4 MB`) and sanitized `R0.svrf` templates (`@LITHO_MODEL_ROOT@` placeholders) are distributed.

---

## Key Results (Zero-Leakage Unseen `very_dense` OOD Split)

- **16 Training Layouts**: `metal_01..08` + `poly_01..08` (`very_sparse` / `sparse` / `medium` / `dense`)
- **4 Permanently Held-Out Unseen Test Layouts**: `metal_09`, `metal_10`, `poly_09`, `poly_10` (`very_dense`)

### 1. Black-Box Experience Progression (`V0 -> V4`, 490 unseen transitions / 74 groups)

| Checkpoint / Surrogate | Arena Hours | Train Trials | Top-1 Hit (Lin. ↑) | Pure Rank Hit ↑ | Top-1 Regret ↓ | NDCG@3 ↑ | ΔEPE Spearman ↑ | ΔEPE MAE ↓ | Fail ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | — | — | 44.4% | 44.4% | 2.799 | — | 0.000 | — | — |
| `V0` (Seed) | 0.0 h | 2,262 | 70.3% | 68.9% | 1.444 | 0.908 | 0.200 | 0.699 nm | 0.059 |
| `V4` (Final EnMem-VPE) | 28.4 h | 15,274 | **82.4%** | **78.4%** | **0.814** | 0.926 | 0.434 | 0.641 nm | 0.032 |
| Standard Neural (BCE+MSE) | 28.4 h | 15,274 | 73.0% | 73.0% | 1.088 | 0.910 | 0.389 | 0.580 nm | **0.032** |
| Tabular GBDT (78 feats) | 28.4 h | 15,274 | 78.4% | 75.7% | 0.848 | **0.930** | **0.513** | **0.509 nm** | **0.022** |

### 2. Exploratory Closed-Loop Real-Calibre Evaluation (12 trials/layout, 48 runs/arm)

| System (Frozen Qwen3.8-100B Actor) | Arena | M09 (27.49) | M10 (24.62) | P09 (17.69) | P10 (18.07) | Mean Final MaxEPE ↓ | Mean Gain ↑ | Fail Rate ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Actor Only Baseline | — | 21.52 nm | 20.15 nm | 13.60 nm | 15.25 nm | 17.63 nm | +4.34 nm | 18.8% (9/48) |
| `+ EnMem-VPE V0` (EV) | 0.0 h | 27.41 nm | 23.41 nm | 15.10 nm | 16.85 nm | 20.69 nm | +1.28 nm | 10.4% (5/48) |
| `+ EnMem-VPE V2` (EV) | 10.2 h | 27.15 nm | 15.41 nm | **12.79 nm** | 15.22 nm | 17.64 nm | +4.33 nm | 10.4% (5/48) |
| `+ EnMem-VPE V4` (Linear) | 28.4 h | 26.25 nm | **14.64 nm** | 15.16 nm | **15.20 nm** | 17.81 nm | +4.16 nm | **0.0%** (0/48) |
| **`+ EnMem-VPE V4` (EV)** | 28.4 h | **16.25 nm** | 19.17 nm | 13.39 nm | **15.20 nm** | **16.00 nm** | **+5.97 nm** | 6.25% (3/48) |

---

## Quick Start

### Python Advisor API

```python
from enmem.litho_vpe import EnMemVPEAdvisor, serialize_candidate

advisor = EnMemVPEAdvisor("checkpoints/enmem_vpe_435m_v4.safetensors", decision_rule="ev")
texts = [
    serialize_candidate(
        domain="metal",
        pattern_family="very_dense",
        before_metrics=current_metrics,
        parent_deck=parent_svrf,
        child_deck=cand_svrf,
    )
    for cand_svrf in actor_candidate_decks
]
best_idx = advisor.pick_best(texts)
```

### HTTP Advisor Microservice

```bash
enmem-vpe-server --ckpt checkpoints/enmem_vpe_435m_v4.safetensors --port 8790 --decision-rule ev
# POST http://127.0.0.1:8790/score  {"texts": [...]}
```

---

## Offline Dry Run & Closed-Loop Calibre Play

Run `EnMem-VPE-435M` on unseen FreePDK45 `metal_09` recipe edits offline (no Calibre license required):

```bash
HF_HUB_OFFLINE=1 python examples/litho_arena/play_calibre_closed_loop.py \
  --case metal_09 \
  --ckpt checkpoints/enmem_vpe_435m_v4.safetensors \
  --local-files-only \
  --dry-run
```

To run closed-loop optimization with your own licensed Calibre toolchain (`CALIBRE_HOME`, `LITHO_MODEL_ROOT`, `MGLS_LICENSE_FILE`, `VPEVOLVE_REPO`) and any OpenAI-compatible LLM (`OPENAI_BASE_URL`, `OPENAI_MODEL`), see [`examples/litho_arena/README.md`](../../examples/litho_arena/README.md) and [`checkpoints/README.md`](../../checkpoints/README.md).
