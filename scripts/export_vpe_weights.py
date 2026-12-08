"""Convert EnMem-VPE PyTorch checkpoints (.pt) into compact bfloat16 .safetensors files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(pt_path: Path, out_path: Path, dtype: torch.dtype = torch.bfloat16) -> dict:
    raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
        tag = str(raw.get("tag", out_path.stem))
        model_name = str(raw.get("model_name", "microsoft/deberta-v3-large"))
        max_len = int(raw.get("max_len", 384))
        train_rows = raw.get("train_rows")
        arena_hours = raw.get("arena_hours")
        unseen_metrics = raw.get("unseen_metrics")
    else:
        sd = raw
        tag = out_path.stem
        model_name = "microsoft/deberta-v3-large"
        max_len = 384
        train_rows = None
        arena_hours = None
        unseen_metrics = None

    cast_sd = {}
    for k, v in sd.items():
        if torch.is_floating_point(v):
            cast_sd[k] = v.detach().to(dtype).contiguous()
        else:
            cast_sd[k] = v.detach().contiguous()

    meta = {
        "tag": tag,
        "model_name": model_name,
        "max_len": str(max_len),
        "dtype": str(dtype).replace("torch.", ""),
    }
    if train_rows is not None:
        meta["train_rows"] = str(train_rows)
    if arena_hours is not None:
        meta["arena_hours"] = str(arena_hours)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(cast_sd, str(out_path), metadata=meta)
    return {
        "filename": out_path.name,
        "tag": tag,
        "model_name": model_name,
        "max_len": max_len,
        "dtype": meta["dtype"],
        "train_rows": train_rows,
        "arena_hours": arena_hours,
        "unseen_metrics": unseen_metrics,
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export EnMem-VPE checkpoints to .safetensors")
    ap.add_argument("--src-dir", required=True, help="Directory with dlec_critic_v{0,2,4}.pt")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--fp32", action="store_true", help="Keep fp32 instead of bfloat16")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    dtype = torch.float32 if args.fp32 else torch.bfloat16

    entries = []
    for milestone in ("v0", "v2", "v4"):
        src = src_dir / f"dlec_critic_{milestone}.pt"
        if not src.exists():
            continue
        dst = out_dir / f"enmem_vpe_435m_{milestone}.safetensors"
        info = export_one(src, dst, dtype=dtype)
        entries.append(info)
        print("Exported %s (%.1f MB, sha256=%s)" % (dst.name, info["size_bytes"] / 1e6, info["sha256"][:12]), flush=True)

    manifest = {
        "schema": "enmem.vpe.checkpoints/1",
        "hf_repo_hint": "True-Litianyi/EnMem-VPE-435M",
        "backbone": "microsoft/deberta-v3-large",
        "checkpoints": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
