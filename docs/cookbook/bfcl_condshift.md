# BFCL-CondShift & SemanticShift Reproduction Cookbook

Reproduces the 5-seed `s3_val`-selected (`Option-B`) continual control, streaming sawtooth, 5-LLM zero-shot portability, semantic shift symmetry, and 4-stage reversal suites.

## 1. Dataset Splits

Place prepared JSONL splits under `<DATA_DIR>`:
- `stage1_train.jsonl`, `stage1_test.jsonl`
- `stage2_train.jsonl`, `stage2_test.jsonl`
- `stage3_train.jsonl`, `stage3_test.jsonl`
- `retained_test.jsonl`, `cond_stress.jsonl`

## 2. Run 5-Seed Continual Benchmark (`gamma_DER=0, lam=0.3, anc=100`)

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 enmem-continual \
  --data-dir data/condshift_v2 \
  --seeds 42 123 2026 7 999 \
  --ce-aux 0.3 \
  --anchor-budget 100 \
  --output-dir results
```

## 3. Run Explicit RAG / Contrastive ICL / S2 Transfer

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 enmem-transfer \
  --data-dir data/condshift_v2 \
  --backend hf \
  --model-name Qwen/Qwen2-7B-Instruct \
  --mode contrastive \
  --top-k 6 \
  --out results/contrastive_qwen7b.json
```

## 4. Streaming Bleed-Recovery & Threshold-Free Gate Evaluation

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 enmem-sawtooth --data-dir data/condshift_v2 --out results/sawtooth.json
enmem-gate-metrics --preds results/preds_seed42.json --out results/gate_metrics.json
```

## 5. `BFCL-SemanticShift` & 4-Stage Bidirectional Reversal

```bash
enmem-build-semantic-shift --data-dir data/condshift_v2 --out-dir data/semantic_shift_v1 --api-url http://localhost:8000/v1/chat/completions
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 enmem-semantic-shift --condshift-dir data/condshift_v2 --semantic-dir data/semantic_shift_v1
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 enmem-stage4-reversal --data-dir data/condshift_v2 --sampling stratified
```
