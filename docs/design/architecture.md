# Architecture Design: Experience as Intuitive Encoder Memory (`EnMem`)

## 1. Two-Layer Control Separation

EnMem separates **auditable explicit records** from **fast parametric encoder memory**:

1. **Layer 1A — Structured Explicit Bank ($\mathcal{E}$, "Source Code")**: Auditable tuples $(x_i, y^*_i, p_{\mathrm{S2},i}, c_i, \mathrm{active}_i)$ storing parsed policy metadata so invalidated permissions can be purged cleanly ($\mathrm{active}_i \leftarrow \mathrm{False}$), either via structured flags or non-oracle LLM/TF-IDF policy auditors (`enmem.auditor`).
2. **Layer 1B — Optional Transient Fast Channel ($\mathcal{F}$, "JIT Patch Cache")**: Bounded FIFO buffer ($M_{\max}=256$) storing normalized query `[CLS]` embeddings paired with canonical tool identifiers and emitting zero-sum hinge-cosine logit shifts when step feedback is available between compilations.
3. **Layer 2 — Compiled Parametric Encoder Memory ($f_\theta$, "Compiled Binary")**: Bidirectional `DeBERTa-v3` cross-encoder scoring query–candidate pairs concurrently in ~39 ms (zero prompt tokens) for routine routing (`\hat{p} >= tau`) or candidate re-ranking (`EnMem-VPE`), escalating uncertain states (`\hat{p} < tau`) zero-shot to any swappable System-2 LLM (`1.5B–100B`).

## 2. Core Compilation Mechanisms

- **Compile-and-Flush ($\mathcal{F} \leftarrow \emptyset$)**: Frozen radial cosine kernels blur delimiter/contextual boundaries across shared tools (`CandOvl` drop). Consolidating boundaries into cross-attention weights and immediately flushing $\mathcal{F}$ recovers benign precision (`74.3% -> 92.6%` Retained accuracy in 5-seed evaluation).
- **Policy-Aware Purging**: Under conditional semantic shift, retaining unpurged Stage 1–2 replay targets `(factor_a=True, factor_b=True, is_refusal=False)` distills obsolete execution permissions (`DER++` falls to `53.0%` Stress). Deactivating invalidated anchors avoids retention–adaptation conflict; paired with `gamma_DER = 0`, overlapping compliant queries avoid pull-back toward pre-shift logits.
- **Bounded-Gradient Brier Regularization**: Under strict 5-seed `s3_val` validation selection, scalar Temperature Scaling can also reduce ECE in both stationary and shifted slices when Stage-3 SFT is overconfident across both (`T* ~ 1.42`). Empirically, Brier scoring primarily reduces catastrophic cross-seed variance (`±7.9` vs. `±25.0` Focal / `±21.6` DER++ / `±13.2` CE) while achieving top `S3` (`89.5%`), top `Full-Stream Cov@5%Risk` (`91.8%`), lowest `Full-Stream AURC` (`1.70%`), and lowest conditional `Cond-Stress AURC` (`12.2%`).
