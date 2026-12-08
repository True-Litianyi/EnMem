"""Calibration and I/O helpers."""

from __future__ import annotations

import importlib
from typing import Any

from enmem.utils.io import build_cand_overlap_slice, load_jsonl, save_jsonl, set_seed

_CAL_EXPORTS = {
    "apply_refusal_vector_scaling",
    "brier_loss",
    "compute_aurc_and_coverage",
    "compute_ece",
    "compute_selective_auroc",
    "fit_refusal_vector_scaling",
}

__all__ = sorted(
    _CAL_EXPORTS | {"build_cand_overlap_slice", "load_jsonl", "save_jsonl", "set_seed"}
)


def __getattr__(name: str) -> Any:
    if name in _CAL_EXPORTS:
        mod = importlib.import_module("enmem.utils.calibration")
        return getattr(mod, name)
    raise AttributeError(f"module 'dlec.utils' has no attribute {name!r}")
