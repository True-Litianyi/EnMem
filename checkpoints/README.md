---
license: apache-2.0
base_model: microsoft/deberta-v3-large
pipeline_tag: text-classification
tags:
  - eda
  - opc
  - lithography
  - continual-learning
  - calibration
  - brier-score
---

# EnMem-VPE-435M Checkpoints

Black-box compiled physical OPC intuition encoders (`microsoft/deberta-v3-large`, `435M`, `bfloat16` `.safetensors`).
Large weight binaries are excluded from Git via `.gitignore` and tracked here alongside [`manifest.json`](manifest.json).

## Released Milestones (Zero-Leakage Unseen `very_dense` OOD Split)

| File | Tag | Dtype | Size | Arena Hours | Train Trials | Unseen Top-1 Hit (Lin. ↑) | Unseen Top-1 Regret ↓ | SHA256 (prefix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `enmem_vpe_435m_v0.safetensors` | `V0` | `bfloat16` | `868.1 MB` | `0.0 h` | `2,262` | `70.27%` | `1.444` | `a4f5b73b9386...` |
| `enmem_vpe_435m_v2.safetensors` | `V2` | `bfloat16` | `868.1 MB` | `10.24 h` | `7,268` | `70.27%` | `1.197` | `22385bf29962...` |
| `enmem_vpe_435m_v4.safetensors` | `V4` | `bfloat16` | `868.1 MB` | `28.39 h` | `15,274` | **`82.43%`** | **`0.814`** | `81d320911a8e...` |

Full SHA256 checksums and metric dictionaries are stored in [`checkpoints/manifest.json`](manifest.json).

## Downloading Weights

```bash
hf download Tianyihaha12138/EnMem-VPE-435M --local-dir checkpoints
```

Or pass a local `.safetensors` / Hugging Face repo identifier directly to `EnMemVPEAdvisor`:

```python
from enmem.litho_vpe import EnMemVPEAdvisor

advisor = EnMemVPEAdvisor("checkpoints/enmem_vpe_435m_v4.safetensors", decision_rule="ev")
```

## Exporting Custom Checkpoints

After training with [`examples/litho_arena/train_vpe_critic.py`](../examples/litho_arena/train_vpe_critic.py), convert fp32 `.pt` files to portable `bfloat16` `.safetensors` with embedded metadata headers (`tag`, `model_name`, `max_len`):

```bash
python scripts/export_vpe_weights.py --src-dir /path/to/pt_dir --out-dir checkpoints
```

Maintainer upload to Hugging Face Hub:

```bash
hf upload-large-folder Tianyihaha12138/EnMem-VPE-435M checkpoints/ --repo-type model
```
