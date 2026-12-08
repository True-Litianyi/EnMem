"""EnMem-VPE: IP-Preserving Black-Box Physical Intuition Encoder for VPEvolve."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "EnMemVPEAdvisor": ("enmem.litho_vpe.model", "EnMemVPEAdvisor"),
    "EnMemVPECritic": ("enmem.litho_vpe.model", "EnMemVPECritic"),
    "DLECMultiHeadCritic": ("enmem.litho_vpe.model", "DLECMultiHeadCritic"),
    "DLECVPEAdvisor": ("enmem.litho_vpe.model", "DLECVPEAdvisor"),
    "compute_candidate_utility": ("enmem.litho_vpe.model", "compute_candidate_utility"),
    "clip_gds_with_halo": ("enmem.litho_vpe.rdb_clipper", "clip_gds_with_halo"),
    "parse_calibre_rdb": ("enmem.litho_vpe.rdb_clipper", "parse_calibre_rdb"),
    "extract_knobs_from_svrf": ("enmem.litho_vpe.serializer", "extract_knobs_from_svrf"),
    "serialize_candidate": ("enmem.litho_vpe.serializer", "serialize_candidate"),
    "serialize_transition": ("enmem.litho_vpe.serializer", "serialize_transition"),
    "update_knobs_from_ops": ("enmem.litho_vpe.serializer", "update_knobs_from_ops"),
    "update_knobs_from_diff": ("enmem.litho_vpe.serializer", "update_knobs_from_diff"),
    "unified_svrf_diff": ("enmem.litho_vpe.serializer", "unified_svrf_diff"),
    "compute_composite_reward": ("enmem.litho_vpe.serializer", "compute_composite_reward"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module 'enmem.litho_vpe' has no attribute {name!r}")
