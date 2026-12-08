"""Core EnMem package exports (PEP-562 lazy loading for lightweight environments)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "LLMPolicyAuditor": ("enmem.auditor", "LLMPolicyAuditor"),
    "TfidfPolicyAuditor": ("enmem.auditor", "TfidfPolicyAuditor"),
    "evaluate_auditor_confusion": ("enmem.auditor", "evaluate_auditor_confusion"),
    "purge_by_ids": ("enmem.auditor", "purge_by_ids"),
    "simulate_noisy_purge": ("enmem.auditor", "simulate_noisy_purge"),
    "CompileConfig": ("enmem.config", "CompileConfig"),
    "DLECConfig": ("enmem.config", "DLECConfig"),
    "EnMemConfig": ("enmem.config", "EnMemConfig"),
    "EncoderConfig": ("enmem.config", "EncoderConfig"),
    "FastChannelConfig": ("enmem.config", "FastChannelConfig"),
    "GateConfig": ("enmem.config", "GateConfig"),
    "System2Config": ("enmem.config", "System2Config"),
    "HuggingFaceS2Client": ("enmem.model_runner.system2_client", "HuggingFaceS2Client"),
    "OpenAICompatibleS2Client": ("enmem.model_runner.system2_client", "OpenAICompatibleS2Client"),
    "System1Encoder": ("enmem.model_runner.system1_encoder", "System1Encoder"),
    "DualLayerRouter": ("enmem.routing", "DualLayerRouter"),
    "SelectiveGate": ("enmem.routing", "SelectiveGate"),
    "SemanticKernelFastChannel": ("enmem.routing", "SemanticKernelFastChannel"),
    "compile_stage": ("enmem.stages", "compile_stage"),
    "evaluate_split": ("enmem.stages", "evaluate_split"),
    "fit_temperature": ("enmem.stages", "fit_temperature"),
    "purge_invalidated_records": ("enmem.stages", "purge_invalidated_records"),
    "train_brier_epoch": ("enmem.stages", "train_brier_epoch"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'enmem' has no attribute {name!r}")
