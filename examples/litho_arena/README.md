# Litho-Arena: FreePDK45 Closed-Loop OPC & Scaling Suite

This folder packages the open-source FreePDK45 layout suite, archived benchmark tables, and complete end-to-end scripts for **EnMem-VPE-435M** and **Litho-Arena**.

> **Licensing Notice**: Commercial EDA binaries (Mentor Calibre), `license.dat` license servers, and proprietary lithography optical process models are **not** included. All 20 bundled FreePDK45 `R0.svrf` recipes use `@LITHO_MODEL_ROOT@` placeholders and are intended for users bringing their own licensed Calibre toolchain and PDK/optical models.

---

## Bundled Assets

- [`layouts_freepdk45/`](layouts_freepdk45/cases.json): `20` FreePDK45 `layout.gds` + sanitized `R0.svrf` cases (`1.4 MB` total):
  - **16 Training Layouts**: `metal_01..metal_08`, `poly_01..poly_08` (`very_sparse` / `sparse` / `medium` / `dense`)
  - **4 Permanently Held-Out Unseen OOD Test Layouts**: `metal_09`, `metal_10`, `poly_09`, `poly_10` (`very_dense`)
- [`results/`](results/scaling_scoreboard.json): Verified archived outputs (`metrics_v0..v4.json`, `scaling_scoreboard.json`, `seed_split_summary.json`, `surrogate_and_ev_checks.json`, `showdown_report.json`, `showdown_ev_report.json`, `showdown_gbdt_ev_report.json`, `showdown_40r_report.json`, `showdown_40r_curves.json`).
- **Datasets** (excluded from Git via `.gitignore`, place under `data/litho_arena/` when training or running offline checks):
  `seed_train_16.jsonl`, `arena_v1..v4.jsonl`, `eval_unseen_4.jsonl`, `opc_visual_polygons.json`.

---

## Quickstart 1: Zero-Calibre Offline Dry Run

Test `EnMem-VPE-435M` scoring on real unseen FreePDK45 `metal_09` SVRF knob perturbations without Calibre or an LLM server:

```bash
HF_HUB_OFFLINE=1 python examples/litho_arena/play_calibre_closed_loop.py   --case metal_09   --ckpt checkpoints/enmem_vpe_435m_v4.safetensors   --local-files-only   --dry-run
```

---

## Quickstart 2: Closed-Loop Play with Your Own Calibre + Any OpenAI-Compatible LLM

Configure your local EDA installation, optical model directory, VPEvolve evaluator checkout, and LLM endpoint via environment variables:

```bash
export CALIBRE_HOME=/path/to/calibre
export MGC_HOME="$CALIBRE_HOME"
export MGLS_LICENSE_FILE=port@license-host
export LITHO_MODEL_ROOT=/path/to/litho_models
export VPEVOLVE_REPO=/path/to/vpevolve          # provides SVRF operation catalog & physical runner
# Optional: custom Calibre request template JSON (defaults to $VPEVOLVE_REPO/data/request_template.json if present)
# export CALIBRE_REQUEST_TEMPLATE=/path/to/request_template.json

export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_MODEL=your-model-name
# export OPENAI_API_KEY=your-key

python examples/litho_arena/play_calibre_closed_loop.py   --case metal_09   --ckpt checkpoints/enmem_vpe_435m_v4.safetensors   --rule ev   --rounds 12   --n-cands 8   --local-files-only
```

To run the full `4`-layout unseen `very_dense` showdown against a persistent scoring microservice:

```bash
# Terminal 1: start hot-reloadable EnMem-VPE microservice
enmem-vpe-server --ckpt checkpoints/enmem_vpe_435m_v4.safetensors --port 8790 --decision-rule ev --local-files-only

# Terminal 2: evaluate baseline vs EnMem-VPE V0/V2/V4
python examples/litho_arena/run_unseen_showdown.py   --arms baseline enmem_v0_ev enmem_v2_ev enmem_v4_ev   --score_key ev_score   --report_name showdown_ev_report.json
```

To run the matched **`40`-round showdown** (`Actor Only` vs. `78`-feature `GBDT` vs. `EnMem V4`):

```bash
# Terminal 1: EnMem-VPE V4 microservice
enmem-vpe-server --ckpt checkpoints/enmem_vpe_435m_v4.safetensors --port 8790 --decision-rule ev --local-files-only

# Terminal 2: 78-feature Tabular GBDT surrogate microservice (CPU)
python examples/litho_arena/gbdt_scorer_service.py --port 8796

# Terminal 3: 40-round matched Calibre showdown across the 4 unseen layouts
python examples/litho_arena/run_long_showdown.py --arms enmem_v4_ev gbdt_ev baseline --n_trials 40
```

---

## Script Reference

| Script | Purpose | Requires Calibre? |
| :--- | :--- | :---: |
| [`play_calibre_closed_loop.py`](play_calibre_closed_loop.py) | Single-layout closed-loop OPC player (`--dry-run` offline mode included) | Only without `--dry-run` |
| [`train_vpe_critic.py`](train_vpe_critic.py) | Train `EnMem-VPE-435M` with Brier calibration + GRPO ranking (`V0..V4`) | No |
| [`run_surrogate_checks.py`](run_surrogate_checks.py) | Reproduce Table/OOD checks (`EV` rule, 78-feature Tabular GBDT, BCE+MSE ablation) | No |
| [`build_seed_dataset.py`](build_seed_dataset.py) | Build zero-leakage `seed_train_16.jsonl` / `eval_unseen_4.jsonl` from raw traces | No |
| [`phase0_clip_and_audit.py`](phase0_clip_and_audit.py) | Verify `±2.0 µm` optical-halo RDB clipping fidelity & parallel concurrency | Yes |
| [`prepare_arena_clips.py`](prepare_arena_clips.py) | Clip `16` training FreePDK45 layouts around top-2 hotspots (blocks unseen cases) | Yes |
| [`litho_arena.py`](litho_arena.py) | 7-way parallel physical OPC self-play collector (LLM Actor + TuRBO-BO + EnMem-VPE) | Yes |
| [`run_scaling_campaign.py`](run_scaling_campaign.py) | Unattended `V0 -> V1 -> V2 -> V3 -> V4` arena + compile + scoreboard loop | Yes |
| [`run_unseen_showdown.py`](run_unseen_showdown.py) | Head-to-head full-window evaluation on unseen `metal_09/10`, `poly_09/10` | Yes |
| [`extract_opc_viz.py`](extract_opc_viz.py) | Extract KLayout Target/OPC/SRAF/Wafer/PV-Band polygons for visualization | Yes |
| [`gbdt_scorer_service.py`](gbdt_scorer_service.py) | Serve the `78`-feature Tabular GBDT + Edit-SVD baseline over HTTP (`--verify-only` included) | No |
| [`run_long_showdown.py`](run_long_showdown.py) | Resumable `40`-round closed-loop Calibre showdown (`EnMem V4` vs. `GBDT` vs. `Actor`) | Yes |
