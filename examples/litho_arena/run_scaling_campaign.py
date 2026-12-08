"""Unattended 24-Hour Litho-Arena Experience Scaling Campaign (V0 -> V1 -> V2 -> V3 -> V4).

Runs the V0 -> V1 -> V2 -> V3 -> V4 experience scaling campaign:
- Calibre 7-way parallel on CPU (16 training layouts ONLY; 4 unseen layouts permanently locked)
- EnMem-VPE-435M scoring (`python -m enmem.litho_vpe.server`) & retraining (`train_vpe_critic.py`)
- OpenAI-compatible LLM Actor configured via `OPENAI_BASE_URL` / `OPENAI_MODEL`
- Updates scaling_scoreboard.json after every milestone V0..V4.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(_ARENA_DIR))

from _arena_env import DEFAULT_CHECKPOINTS_DIR, DEFAULT_DATA_DIR  # noqa: E402

BASE = Path(os.environ.get("LITHO_ARENA_WORK_DIR", "./arena_work"))
VPE_PY = os.environ.get("CALIBRE_PYTHON", sys.executable)
LTY_PY = os.environ.get("TORCH_PYTHON", sys.executable)

CALIBRE_ENV = {
    k: v
    for k, v in {
        "USE_CALIBRE_VCO": os.environ.get("USE_CALIBRE_VCO", ""),
        "CALIBRE_HOME": os.environ.get("CALIBRE_HOME", ""),
        "MGC_HOME": os.environ.get("MGC_HOME", ""),
        "MGLS_LICENSE_FILE": os.environ.get("MGLS_LICENSE_FILE", ""),
        "LM_LICENSE_FILE": os.environ.get("LM_LICENSE_FILE", ""),
        "SALT_LICENSE_SERVER": os.environ.get("SALT_LICENSE_SERVER", ""),
    }.items()
    if v
}

GPU_ENV = {
    "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
    "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "1"),
}

STAGES = [
    # (tag, new_trials, steps_per_ep, elite_resume_prob, train_epochs, lr)
    ("V1", 2000, 12, 0.25, 4, 1.5e-5),
    ("V2", 3000, 15, 0.45, 4, 1.2e-5),
    ("V3", 4000, 14, 0.20, 4, 1.0e-5),
    ("V4", 4000, 14, 0.20, 4, 1.0e-5),
]


def wait_for_scorer(url: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def start_scorer(ckpt_path: Path, port: int = 8790) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(GPU_ENV)
    log_f = (BASE / "logs" / "scorer.log").open("a", encoding="utf-8")
    p = subprocess.Popen(
        [LTY_PY, "-m", "enmem.litho_vpe.server", "--ckpt", str(ckpt_path), "--port", str(port), "--local-files-only"],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    ok = wait_for_scorer("http://127.0.0.1:%d" % port, timeout_s=120)
    if not ok:
        raise RuntimeError("Scorer failed to start for %s" % ckpt_path)
    return p


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=15)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def update_scoreboard() -> None:
    rows = []
    for tag in ["V0", "V1", "V2", "V3", "V4"]:
        mp = BASE / "results" / ("metrics_%s.json" % tag.lower())
        if mp.exists():
            rows.append(json.loads(mp.read_text(encoding="utf-8")))
    sb = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "milestones": rows,
    }
    (BASE / "scaling_scoreboard.json").write_text(json.dumps(sb, indent=2), encoding="utf-8")


def main() -> None:
    (BASE / "logs").mkdir(parents=True, exist_ok=True)
    (BASE / "data").mkdir(parents=True, exist_ok=True)
    (BASE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (BASE / "results").mkdir(parents=True, exist_ok=True)

    update_scoreboard()
    campaign_t0 = time.perf_counter()
    prev_ckpt = DEFAULT_CHECKPOINTS_DIR / "enmem_vpe_435m_v0.safetensors"
    if not prev_ckpt.exists():
        prev_ckpt = BASE / "checkpoints" / "enmem_vpe_435m_v0.safetensors"
    assert prev_ckpt.exists(), "Missing V0 seed checkpoint: %s" % prev_ckpt

    seed_jsonl = DEFAULT_DATA_DIR / "seed_train_16.jsonl"
    if not seed_jsonl.exists():
        seed_jsonl = BASE / "data" / "seed_train_16.jsonl"
    eval_jsonl = DEFAULT_DATA_DIR / "eval_unseen_4.jsonl"
    if not eval_jsonl.exists():
        eval_jsonl = BASE / "data" / "eval_unseen_4.jsonl"
    train_files = [str(seed_jsonl)]
    cum_arena_hours = 0.0

    for idx, (tag, n_new, steps_ep, elite_p, epochs, lr) in enumerate(STAGES, start=1):
        arena_jsonl = BASE / "data" / ("arena_%s.jsonl" % tag.lower())
        out_ckpt = BASE / "checkpoints" / ("enmem_vpe_435m_%s.safetensors" % tag.lower())
        out_metrics = BASE / "results" / ("metrics_%s.json" % tag.lower())

        # Skip stage cleanly if checkpoint already completed (resumable!)
        if out_ckpt.exists() and out_metrics.exists():
            print("[CAMPAIGN] Stage %s already complete, skipping ahead." % tag, flush=True)
            train_files.append(str(arena_jsonl))
            prev_ckpt = out_ckpt
            m_prev = json.loads(out_metrics.read_text(encoding="utf-8"))
            cum_arena_hours = float(m_prev.get("arena_hours", cum_arena_hours))
            continue

        # 1. Start EnMem-VPE scorer serving previous milestone checkpoint
        print("\n=== [CAMPAIGN %s] Starting Scorer (%s) & Launching 7-Way Litho-Arena (target=%d trials) ===" % (tag, prev_ckpt.name, n_new), flush=True)
        scorer_p = start_scorer(prev_ckpt, port=8790)

        stage_t0 = time.perf_counter()
        arena_env = os.environ.copy()
        arena_env.update(CALIBRE_ENV)
        if CALIBRE_ENV.get("CALIBRE_HOME"):
            arena_env["PATH"] = CALIBRE_ENV["CALIBRE_HOME"] + "/bin:" + arena_env.get("PATH", "")

        try:
            cmd = [
                VPE_PY,
                "-u",
                str(_ARENA_DIR / "litho_arena.py"),
                "--out_jsonl",
                str(arena_jsonl),
                "--round_tag",
                tag,
                "--target_trials",
                str(n_new),
                "--steps_per_episode",
                str(steps_ep),
                "--workers",
                "7",
                "--scorer_url",
                "http://127.0.0.1:8790",
                "--elite_resume_prob",
                str(elite_p),
                "--seed",
                str(100 * idx + 42),
            ]
            with (BASE / "logs" / ("arena_%s.log" % tag.lower())).open("a", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, env=arena_env, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise RuntimeError("litho_arena %s exited with code %d" % (tag, proc.returncode))
        finally:
            stop_proc(scorer_p)

        stage_hours = (time.perf_counter() - stage_t0) / 3600.0
        cum_arena_hours += stage_hours
        train_files.append(str(arena_jsonl))

        # 2. Train next EnMem-VPE milestone with FULL cumulative replay + GRPO + Brier!
        print(
            "\n=== [CAMPAIGN %s] Arena Done (%.2fh, cum=%.2fh). Compiling EnMem-VPE %s ==="
            % (tag, stage_hours, cum_arena_hours, tag),
            flush=True,
        )
        train_env = os.environ.copy()
        train_env.update(GPU_ENV)
        t_cmd = [
            LTY_PY,
            "-u",
            str(_ARENA_DIR / "train_vpe_critic.py"),
            "--train_files",
            *train_files,
            "--eval_file",
            str(eval_jsonl),
            "--out_ckpt",
            str(out_ckpt),
            "--out_metrics",
            str(out_metrics),
            "--tag",
            tag,
            "--epochs",
            str(epochs),
            "--batch_size",
            "16",
            "--grad_accum",
            "2",
            "--lr",
            str(lr),
            "--arena_hours",
            str(round(cum_arena_hours, 2)),
        ]
        with (BASE / "logs" / ("train_%s.log" % tag.lower())).open("w", encoding="utf-8") as lf:
            t_proc = subprocess.run(t_cmd, env=train_env, stdout=lf, stderr=subprocess.STDOUT)
        if t_proc.returncode != 0:
            raise RuntimeError("train_vpe_critic %s exited with code %d" % (tag, t_proc.returncode))

        prev_ckpt = out_ckpt
        update_scoreboard()
        print(
            "[CAMPAIGN %s] MILESTONE SAVED & SCOREBOARD UPDATED! (total elapsed=%.2fh)"
            % (tag, (time.perf_counter() - campaign_t0) / 3600.0),
            flush=True,
        )

    print("\n=== ALL 5 MILESTONES V0 -> V4 COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
