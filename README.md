<div align="center">

<img src="assets/enmem-logo.png" alt="EnMem Logo" width="108">

# EnMem: Experience as Intuitive Encoder Memory

**Separating Rule Editing from Fast Calibrated Execution via Dual-Layer Experience Compilation**

*Tianyi Li<sup>1,2</sup>, Wenxuan Dong<sup>1</sup>, Nan Wang<sup>1,2</sup>, Donger Luo<sup>1</sup>, Xinyun Zhang<sup>1†</sup>, Hao Geng<sup>1†</sup>*  
<sup>1</sup>ShanghaiTech University &nbsp;·&nbsp; <sup>2</sup>ZeroShot Co., Ltd

[![Project Website](https://img.shields.io/badge/Website-3D%20Interactive%20Lab-8E3B46?style=flat-square)](https://true-litianyi.github.io/EnMem/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-EnMem--VPE--435M-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Tianyihaha12138/EnMem-VPE-435M)
[![License](https://img.shields.io/badge/License-Apache_2.0-4E7B6D?style=flat-square)](https://opensource.org/licenses/Apache-2.0)

<br>

<img src="assets/fig_page1_teaser.png" alt="EnMem Paradigm Contrast: Handbook Retrieval vs. Generative Memory vs. Calibrated Encoder Memory" width="760">

</div>

---

## Core Idea

Instead of re-reading growing handbooks in prompts on every turn—or baking mutable history straight into neural weights that cannot cleanly erase old habits—**EnMem separates rule editing from fast execution**:

1. **Layer 1A · Auditable Explicit Bank ($\mathcal{E}$):** Stores verified interaction traces outside neural weights so outdated permissions can be deactivated in place ($\mathrm{active}_i \leftarrow \mathrm{False}$) without wiping valid domain memory.
2. **Layer 1B · Transient Fast Channel ($\mathcal{F} \to \emptyset$):** Captures immediate step feedback in `<1 ms` via cosine-kernel residuals, then flushes completely ($\mathcal{F} \leftarrow \emptyset$) after consolidation to eliminate shared-tool radial bleed.
3. **Layer 2 · Brier-Compiled Cross-Encoder ($f_\theta$, $435$M) & Gate ($\tau$):** Compiles active experience into a compact, zero-token cross-encoder (`20–39 ms`) with calibrated probabilities—supporting both **Mode 2a** selective tool gating across 5 heterogeneous System-2 LLMs (`1.5B–100B`) and **Mode 2b** closed-loop semiconductor OPC candidate ranking (`Litho-Arena`).

<div align="center">
  <img src="assets/fig_method_overview.png" alt="EnMem Dual-Layer Closed-Loop Architecture" width="840">
</div>

---

## Interactive Showcase

Visit the **[EnMem 3D Project Website](https://true-litianyi.github.io/EnMem/)** to explore:
- Interactive 3D Dual-Layer Compile-and-Flush Manifold (`BFCL-CondShift`) with live Confidence Gate $\tau$ control;
- Top-down & 3D extruded real Calibre 2022.2 GDS Wafer Contour inspection (`Baseline R0 21.25 nm` vs. `EnMem V4 3.56 nm`);
- Dedicated five-seed benchmark switchboards, `Proposition 3.1` calibration curve lab, and verified execution traces.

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
