<div align="center">

<img src="assets/enmem-logo.png" alt="EnMem Logo" width="108">

# EnMem: Experience as Intuitive Encoder Memory

**From Explicit Rules to Calibrated Intuition: Dual-Layer Experience Compilation for Decoupled Domain Agents**

*Tianyi Li<sup>1,2</sup>, Wenxuan Dong<sup>1</sup>, Nan Wang<sup>1,2</sup>, Donger Luo<sup>1</sup>, Xinyun Zhang<sup>1</sup>, Hao Geng<sup>1†</sup>*  
<sup>1</sup>ShanghaiTech University &nbsp;·&nbsp; <sup>2</sup>ZeroShot Co., Ltd

[![Project Page](https://img.shields.io/badge/Project_Page-EnMem-7D3540.svg)](https://true-litianyi.github.io/EnMem/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-EnMem--VPE--435M-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Tianyihaha12138/EnMem-VPE-435M)
[![License](https://img.shields.io/badge/License-Apache_2.0-4E7B6D.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

<br>

<img src="assets/fig_page1_teaser.png" alt="EnMem Paradigm Overview" width="760">

</div>

---

## Overview

Operational governance for tool-routing and engineering agents rarely shifts by globally retiring tools; instead, permissions shift **conditionally** within the exact same tool neighborhood. **EnMem** decouples agent memory from any single System-2 LLM by separating an auditable Explicit Experience Layer from periodic compilation into a compact cross-encoder memory:

1. **Layer 1A — Explicit Experience Bank ($\mathcal{E}$)**: Stores verified interaction tuples for surgical policy-aware purging (`active <- False`), supporting structured flags as well as non-oracle LLM-as-a-Judge and TF-IDF policy auditors (`enmem.auditor`).
2. **Layer 1B — Optional Transient Fast Channel ($\mathcal{F}$)**: Absorbs observable step-level corrections sub-millisecond via candidate-permutation-invariant zero-sum cosine logit residuals (`enmem.routing.SemanticKernelFastChannel`), then immediately flushes ($\mathcal{F} \leftarrow \emptyset$) after consolidation.
3. **Layer 2 — Compiled Parametric Encoder Memory ($f_\theta$) & Gate ($\tau$)**: Compiles purged experiences via multi-class Brier scoring into a `435M` `DeBERTa-v3-large` cross-encoder (`~39 ms`, `0` prompt tokens) that routes confident decisions locally and escalates ambiguous states zero-shot across swappable System-2 LLMs (`1.5B–100B`), or transfers to continuous multi-head candidate scoring in semiconductor OPC (**`EnMem-VPE-435M`**).

<p align="center">
  <img src="assets/fig_method_overview.png" alt="EnMem Architecture" width="840">
</p>

---

## Verified Benchmark Results (`BFCL-CondShift`, 5 Independent Runs)

Evaluated across five matched runs (`42, 123, 2026, 7, 999`) with hyperparameters selected exclusively on held-out `s3_val` (`lambda_ce=0.3`, `N_anc=100`, `gamma_DER=0`; bold marks best continual System 1 learner per metric):

| Method | Retained (%) ↑ | Stage 3 (%) ↑ | Cond-Stress (%) ↑ | Full-Stream (%) ↑ | Full-Stream Cov@5%Risk (%) ↑ | Full-Stream AURC (%) ↓ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Static / Non-Continual Baselines* | | | | | | | |
| Static System 1 | 91.1 ± 1.1 | 77.9 ± 1.8 | 5.5 ± 1.3 | 87.2 ± 1.2 | 19.4 ± 34.0 | 8.17 ± 2.05 | 41.0 |
| Frozen + DLC (Kernel Only) | 69.5 ± 2.4 | 68.3 ± 1.9 | 91.6 ± 4.4 | 69.2 ± 2.0 | 52.0 ± 4.7 *(FRR 73.7%)* | 10.36 ± 1.37 | 39.3 |
| *Continual System 1 Learners* | | | | | | | |
| Naive Continual SFT | 90.5 ± 2.2 | 87.0 ± 3.8 | **80.2 ± 6.5** | 89.4 ± 2.6 | 85.0 ± 8.2 | 2.31 ± 0.79 | 39.6 |
| Naive SFT + TempScale | 90.5 ± 2.2 | 87.0 ± 3.8 | **80.2 ± 6.5** | 89.4 ± 2.6 | 86.1 ± 7.5 | 2.13 ± 0.71 | 39.2 |
| DER++ (Unpurged Replay) | **92.9 ± 0.8** | 85.4 ± 3.9 | 53.0 ± 21.6 | 90.7 ± 1.5 | 80.9 ± 10.2 | 2.35 ± 1.10 | 41.2 |
| Focal Loss (g=3 + Purged) | 91.1 ± 1.7 | 88.5 ± 4.3 | 76.5 ± 25.0 | 90.3 ± 1.4 | 82.0 ± 18.5 | 2.22 ± 1.18 | 37.6 |
| **Compiled EnMem ($\gamma{=}0$)** | 92.6 ± 2.5 | **89.5 ± 2.7** | **80.2 ± 7.9** | **91.7 ± 2.2** | **91.8 ± 5.9** | **1.70 ± 0.67** | 39.1 |

- **Balanced Continual Adaptivity & Coverage (Propositions 3.1–3.2)**: EnMem leads continual System 1 models on **5 of 6 core metrics**—**Stage-3 accuracy (`89.5%`)**, **Cond-Stress (`80.2%`, tied)**, **Full-Stream accuracy (`91.7%`)**, **Full-Stream Cov@5%Risk (`91.8%`)**, and **Full-Stream AURC (`1.70%`)**, improves Retention by `+2.1 pp` over Naive SFT (`p=0.0196`), and eliminates outlier-run collapse relative to Focal (`±25.0`) and DER++ (`±21.6`) via Policy-Aware Purging (eliminating stale-replay bias) and Brier calibration. *(Note: `Naive SFT + TempScale` achieves lower isolated-slice ECE and matches `Cond-Stress` accuracy.)*
- **`BFCL-SemanticShift` (3 runs)**: Under zero-keyword pragmatic shifts, symmetric `2x` EnMem (`89.3%` Mix, `92.8%` Retained) and asymmetric EnMem (`90.8%` Mix, `91.5%` Retained) resolve pragmatic nuance while literal rules collapse to `18.6%` Mix.

---

## Industrial Validation: Computational Lithography (`EnMem-VPE-435M` + Calibre)

### 1. Offline Pre-Calibre Gate (`VPEvolve-OPCShift`, 1,226 Real Trials, 3 Runs)
Non-invasive safety gating (`enmem.integrations.vpevolve_bridge`) over shared candidate OPC recipes:
- **`EnMem (gamma=0.25)`**: **`90.3 ± 1.3%`** S3 accuracy, **`0.054`** S3 ECE (`2.1x` lower than Naive SFT `0.111`), **`90.3%`** Cov@5%Risk in **`37.3 ms`**.
- **`EnMem (gamma=0.0)`**: `87.6 ± 2.4%` S3 accuracy, `0.071` S3 ECE, `86.0%` Cov@5%Risk in `37.1 ms`.

### 2. Closed-Loop Candidate Re-Ranking (`Litho-Arena` + Exploratory Full-Window Calibre)
Trained on `15,274` real Calibre trajectories across `16` FreePDK45 layouts using `±2.0 µm` RDB Optical-Halo GDS Clipping (`enmem.litho_vpe.rdb_clipper`, up to `25x` parallel throughput), **`EnMem-VPE-435M`** scores `8` actor proposals per round in `<20 ms` with zero plaintext rules exposed:

| Held-Out OOD (`very_dense`, 490 transitions / 74 groups) | Random | `V0` (0h) | `V4` (28.4h) | Matched Tabular GBDT | Standard Neural (BCE+MSE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Top-1 Selection Hit (Linear) ↑ | 44.4% | 70.3% | **82.4%** | 78.4% | 73.0% |
| Top-1 Regret ↓ | 2.799 | 1.444 | **0.814** | 0.848 | 1.088 |

In exploratory `12`-trial full-window Calibre rollouts on 4 unseen `very_dense` FreePDK45 layouts (`metal_09/10`, `poly_09/10`), mounting **`EnMem-VPE-435M (V4, EV)`** onto unmodified `Qwen3.8-100B` improves all four layouts (`17.63 nm -> 16.00 nm` mean `MaxEPE`, `+37.5%` gain) while cutting Calibre failure rate `3.0x` (`18.8% -> 6.25%`).

Extending the matched closed-loop showdown to **`40` rounds** per layout (`480` full-window Calibre runs total across `Actor Only`, `78`-feature `Tabular GBDT`, and zero-feature `EnMem-VPE V4`; `R0 = 21.97 nm`):

| Matched Rollout Arm | `t = 12` ↓ | `t = 20` ↓ | `t = 30` ↓ | `t = 40` ↓ | Final Gain ↑ | Fail @ `20` / `40` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Actor Only (`100B` LLM) | `17.81 nm` | `17.55 nm` | `14.43 nm` | `13.94 nm` | `+8.03 nm` | `11.3%` / `12.5%` |
| + `GBDT` (`78` feat., `EV`) | `16.37 nm` | `15.35 nm` | **`13.85 nm`** | **`13.77 nm`** | **`+8.20 nm`** | `11.3%` / **`7.5%`** |
| **+ `EnMem V4` (`0` feat., `EV`)** | **`16.00 nm`** | **`14.74 nm`** | **`13.85 nm`** | `13.83 nm` | `+8.14 nm` | **`5.0%`** / **`7.5%`** |

- **Any-time efficiency (`t = 20–30`)**: `EnMem V4` leads at `t = 20` (`14.74 nm`, `-2.80 nm` over standalone LLM and `2.25×` fewer failures) and matches standalone Actor@40 **10 rounds early** (`t = 30`), reaching asymptotic parity with the `78`-feature GBDT directly from raw SVRF diffs.

<p align="center">
  <img src="assets/fig_litho_arena_scaling.png" alt="Litho-Arena Scaling and Closed-Loop Calibre" width="640">
</p>

---

## Repository Structure

```text
EnMem/
├── .github/workflows/ci.yml        # Automated ruff lint & pytest CI
├── CITATION.cff                    # Machine-readable citation metadata
├── pyproject.toml                  # Package metadata & CLI entrypoints
├── assets/                         # High-resolution paper figures
├── checkpoints/                      # EnMem-VPE-435M weight manifest & download guide
├── examples/litho_arena/           # FreePDK45 layouts, 40R Calibre showdown, GBDT scorer & scaling scripts
├── docs/                           # Architecture notes, install guide & cookbooks
├── enmem/                          # Installable Python package (`import enmem`)
│   ├── auditor.py                  # LLM-as-a-Judge & TF-IDF auditors + noise sim
│   ├── config.py                   # Option-B EnMemConfig & compile defaults
│   ├── routing.py                  # Permutation-invariant FastChannel & SelectiveGate
│   ├── stages.py                   # Policy purge, Brier compilation, flush & eval
│   ├── integrations/vpevolve_bridge.py # Non-invasive pre-Calibre dispatcher gate
│   ├── litho_vpe/                  # EnMem-VPE-435M black-box scorer, serializer & RDB clipper
│   ├── model_runner/               # DeBERTa-v3 encoder & OpenAI/HF System-2 clients
│   └── utils/                      # Brier, ECE, AUROC, AURC, RefusalVectorScaling, I/O
├── benchmarks/                     # Reproducible dataset builders & benchmark runners
└── tests/                          # Unit tests (auditor, routing, purge, litho_vpe, bridge)
```

---

## Quick Start

### 1. Install & Verify

```bash
pip install -e ".[dev]"
pytest -v
```

### 2. Core Continual Tool Governance (`BFCL-CondShift`)

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 enmem-continual \
  --data-dir data/condshift_v2 \
  --seeds 42 123 2026 7 999 \
  --output-dir results
```

### 3. Playing with `EnMem-VPE-435M` + Your Own Commercial Calibre

> **Licensing Notice**: Commercial EDA binaries (Calibre), `license.dat`, and optical process models are **not** distributed in this repository. Only FreePDK45 GDS layout windows and sanitized SVRF templates (`@LITHO_MODEL_ROOT@` placeholders) are included. See [docs/cookbook/litho_arena.md](docs/cookbook/litho_arena.md).

Download the compiled `435M` weights from [Hugging Face (`Tianyihaha12138/EnMem-VPE-435M`)](https://huggingface.co/Tianyihaha12138/EnMem-VPE-435M):

```bash
hf download Tianyihaha12138/EnMem-VPE-435M --local-dir checkpoints
```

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

Try it offline on bundled unseen `metal_09` FreePDK45 SVRF edits (zero Calibre/LLM required), or run live with your own licensed Calibre + OpenAI-compatible LLM (see [`examples/litho_arena/README.md`](examples/litho_arena/README.md)):

```bash
HF_HUB_OFFLINE=1 python examples/litho_arena/play_calibre_closed_loop.py \
  --case metal_09 \
  --ckpt checkpoints/enmem_vpe_435m_v4.safetensors \
  --local-files-only \
  --dry-run
```

---

## Citation

```bibtex
@article{li2026enmem,
  title   = {EnMem: Experience as Intuitive Encoder Memory},
  author  = {Li, Tianyi and Dong, Wenxuan and Wang, Nan and Luo, Donger and Zhang, Xinyun and Geng, Hao},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
