# Installation Guide

## Prerequisites

- Python >= 3.10
- PyTorch >= 2.1 (CUDA 11.8/12.x recommended for System-1/Layer-2 training; CPU execution supported for unit tests, evaluation CLIs, and lightweight GBDT baselines)
- HuggingFace Transformers (`>=4.40.0`), `safetensors`, `huggingface-hub`
- Optional for Calibre RDB Halo GDS Clipping: `klayout>=0.29.0`

## Install Editable Package

```bash
git clone https://github.com/True-Litianyi/EnMem.git
cd EnMem
pip install -e ".[dev]"
# Optional GDS clipping support:
pip install -e ".[dev,litho]"
```

For air-gapped cluster environments with pre-cached HuggingFace weights:

```bash
export HF_HUB_OFFLINE=1
```

## Optional System-2 API Configuration

```bash
export ENMEM_S2_BASE_URL="http://localhost:8000/v1/chat/completions"
export ENMEM_S2_MODEL="Qwen/Qwen2-7B-Instruct"
export ENMEM_S2_API_KEY="EMPTY"
```

## Verify Installation

```bash
python -m unittest discover -s tests -v
```
