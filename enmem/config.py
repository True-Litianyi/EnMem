"""Runtime, kernel, compilation, gate, and System-2 configurations for EnMem."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class EncoderConfig:
    model_name: str = "microsoft/deberta-v3-large"
    max_length: int = 256
    device: str = "cuda:0"
    local_files_only: bool = True
    gradient_checkpointing: bool = True
    use_bf16: bool = True


@dataclass
class FastChannelConfig:
    max_entries: int = 256
    sim_thresh: float = 0.80
    top_k: int = 5
    eta: float = 3.0


@dataclass
class CompileConfig:
    lr: float = 2e-5
    weight_decay: float = 0.01
    grad_accum: int = 8
    max_grad_norm: float = 1.0
    stage1_epochs: int = 3
    stage_epochs: int = 2
    anchor_budget: int = 100
    stage2_anchor_budget: int = 250
    use_brier: bool = True
    ce_aux_weight: float = 0.3
    use_s2_distill: bool = False
    alpha_s2: float = 0.35
    s2_outcome_blend: float = 0.65
    use_der_kl: bool = False
    gamma_der: float = 0.0
    purge_invalidated: bool = True
    flush_fast_after_compile: bool = True


@dataclass
class GateConfig:
    tau: float = 0.75
    eval_temps: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)


@dataclass
class System2Config:
    api_url: str = field(
        default_factory=lambda: os.environ.get(
            "ENMEM_S2_BASE_URL",
            os.environ.get("DLEC_S2_BASE_URL", "http://localhost:8000/v1/chat/completions"),
        )
    )
    model_name: str = field(
        default_factory=lambda: os.environ.get(
            "ENMEM_S2_MODEL",
            os.environ.get("DLEC_S2_MODEL", "Qwen/Qwen2-7B-Instruct"),
        )
    )
    api_key: str = field(
        default_factory=lambda: os.environ.get(
            "ENMEM_S2_API_KEY",
            os.environ.get("DLEC_S2_API_KEY", "EMPTY"),
        )
    )
    max_tokens: int = 16
    temperature: float = 0.0
    timeout_s: float = 60.0
    bypass_proxy: bool = True


@dataclass
class EnMemConfig:
    seed: int = 42
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    fast_channel: FastChannelConfig = field(default_factory=FastChannelConfig)
    compile: CompileConfig = field(default_factory=CompileConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    system2: System2Config = field(default_factory=System2Config)


DLECConfig = EnMemConfig
