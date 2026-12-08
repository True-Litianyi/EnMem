"""Shared paths, OpenAI-compatible actor client, and Calibre contract helpers for Litho-Arena."""

from __future__ import annotations

import copy
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ARENA_DIR = Path(__file__).resolve().parent
REPO_ROOT = ARENA_DIR.parent.parent
DEFAULT_LAYOUTS_DIR = ARENA_DIR / "layouts_freepdk45"
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "litho_arena"
DEFAULT_RESULTS_DIR = ARENA_DIR / "results"


def ensure_vpevolve(vpevolve_repo: Optional[str | Path] = None) -> Path:
    """Resolve and add VPEvolve `src/` to `sys.path` when commercial OPC evaluation is enabled."""
    repo = Path(vpevolve_repo or os.environ.get("VPEVOLVE_REPO", "./vpevolve")).expanduser()
    src = repo / "src"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return repo


def get_layouts_dir(layouts_dir: Optional[str | Path] = None) -> Path:
    return Path(layouts_dir or os.environ.get("LITHO_LAYOUTS_DIR", str(DEFAULT_LAYOUTS_DIR))).expanduser()


def load_cases_catalog(layouts_dir: Optional[str | Path] = None) -> List[dict]:
    root = get_layouts_dir(layouts_dir)
    doc = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    return list(doc.get("cases", []))


def render_svrf_for_model(r0_path: Path, litho_model_root: Optional[str] = None) -> str:
    model_root = litho_model_root or os.environ.get("LITHO_MODEL_ROOT", "")
    if not model_root:
        raise RuntimeError(
            "LITHO_MODEL_ROOT is required to run Calibre (pass --litho-model-root or set LITHO_MODEL_ROOT)."
        )
    return r0_path.read_text(encoding="utf-8").replace("@LITHO_MODEL_ROOT@", model_root)


def load_or_build_request(
    *,
    target_gds: Path,
    gauges_json: Path,
    recipe_path: Path,
    target_layer: int,
    work_dir: Path,
    tmpdir: Path,
    max_concurrent_jobs: int = 8,
    request_template: Optional[Path] = None,
    vpevolve_repo: Optional[Path] = None,
) -> dict:
    """Populate a VPEvolve physical backend request from a template or portable default contract."""
    from vpevolve.environment.kernels.common import reference

    tpl_path = request_template
    if tpl_path is None:
        env_tpl = os.environ.get("CALIBRE_REQUEST_TEMPLATE")
        if env_tpl:
            tpl_path = Path(env_tpl).expanduser()
        elif vpevolve_repo is not None:
            cand = vpevolve_repo / "data" / "request_template.json"
            if cand.exists():
                tpl_path = cand

    if tpl_path is not None and tpl_path.exists():
        req = copy.deepcopy(json.loads(tpl_path.read_text(encoding="utf-8")))
    else:
        req = {
            "contract": {
                "input_refs": {},
                "target_layer": int(target_layer),
                "environment": {},
                "max_concurrent_jobs": int(max_concurrent_jobs),
                "resource_pool": str(work_dir / "pool"),
            }
        }

    contract = req.setdefault("contract", {})
    refs = contract.setdefault("input_refs", {})
    refs["target"] = reference(target_gds.resolve())
    refs["gauges"] = reference(gauges_json.resolve())
    rref = reference(recipe_path.resolve())
    refs["recipe"] = rref
    req["recipe_path"] = rref["path"]
    req["recipe_sha256"] = rref["sha256"]
    contract["target_layer"] = int(target_layer)

    env_map = contract.setdefault("environment", {})
    if os.environ.get("USE_CALIBRE_VCO"):
        env_map["USE_CALIBRE_VCO"] = os.environ["USE_CALIBRE_VCO"]
    if os.environ.get("CALIBRE_HOME"):
        env_map["CALIBRE_HOME"] = os.environ["CALIBRE_HOME"]
    if os.environ.get("MGC_HOME"):
        env_map["MGC_HOME"] = os.environ["MGC_HOME"]
    env_map["TMPDIR"] = str(tmpdir.resolve())

    contract["max_concurrent_jobs"] = int(max_concurrent_jobs)
    contract["resource_pool"] = str((work_dir / "pool").resolve())
    return req


def call_openai_chat(
    llm_url: str,
    llm_model: str,
    messages: List[dict],
    *,
    temperature: float = 0.5,
    max_tokens: int = 2048,
    seed: Optional[int] = None,
    timeout: int = 120,
    api_key: Optional[str] = None,
) -> dict:
    """Call any OpenAI-compatible chat completions endpoint."""
    payload: Dict[str, Any] = {
        "model": llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = seed
    headers = {"Content-Type": "application/json"}
    tok = api_key or os.environ.get("OPENAI_API_KEY", "")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(
        llm_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_enmem_scorer(scorer_url: str, texts: List[str], decision_rule: str = "ev") -> List[dict]:
    """Query an EnMem-VPE HTTP scoring server (`python -m enmem.litho_vpe.server`)."""
    if not texts:
        return []
    req = urllib.request.Request(
        scorer_url.rstrip("/") + "/score",
        data=json.dumps({"texts": texts, "decision_rule": decision_rule}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["scores"]
