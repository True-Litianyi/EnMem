#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA_DIR="${1:-data/condshift_v2}"
OUT_DIR="${2:-results/smoke}"

echo "[1/2] Running offline EnMem unit verification..."
PYTHONPATH=. python3 -m unittest discover -s tests -v

if [[ -d "$DATA_DIR" ]]; then
  echo "[2/2] Dataset directory detected at $DATA_DIR; verifying CLI entrypoints..."
  PYTHONPATH=. python3 -m benchmarks.dataset.build_condshift --help >/dev/null
  PYTHONPATH=. python3 -m enmem.litho_vpe.server --help >/dev/null
  echo "CLI entrypoints verified cleanly."
else
  echo "[2/2] Note: pass --data-dir <path> (or link data/) to run full GPU benchmarks."
fi
