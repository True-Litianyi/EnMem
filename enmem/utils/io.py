"""Dataset I/O, reproducible seeding, and diagnostic slice builders."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_cand_overlap_slice(
    retained_records: list[dict[str, Any]],
    s3_records: list[dict[str, Any]],
    cond_stress_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract compliant (non-refusal) queries whose candidate catalog shares a shifted tool."""
    stress_tools = {t for r in cond_stress_records for t in r.get("tool_names", [])}
    return [
        r
        for r in (retained_records + s3_records)
        if r.get("label", 0) != 0 and any(t in stress_tools for t in r.get("tool_names", []))
    ]
