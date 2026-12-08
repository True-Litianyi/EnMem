"""Execution runners for local System-1 encoders and swappable System-2 LLMs."""

from __future__ import annotations

import importlib
from typing import Any

from enmem.model_runner.system2_client import (
    BaseSystem2Client,
    HuggingFaceS2Client,
    OpenAICompatibleS2Client,
    parse_option_index,
)

__all__ = [
    "BaseSystem2Client",
    "HuggingFaceS2Client",
    "OpenAICompatibleS2Client",
    "System1Encoder",
    "encode_candidate_record",
    "parse_option_index",
]


def __getattr__(name: str) -> Any:
    if name in ("System1Encoder", "encode_candidate_record"):
        mod = importlib.import_module("enmem.model_runner.system1_encoder")
        return getattr(mod, name)
    raise AttributeError(f"module 'dlec.model_runner' has no attribute {name!r}")
