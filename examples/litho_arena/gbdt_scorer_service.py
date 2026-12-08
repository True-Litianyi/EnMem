"""HTTP Scoring Service for the 78-Feature Tabular GBDT Surrogate.

Trains HistGradientBoosting + 48-dim Edit-SVD surrogates on the cumulative
Litho-Arena transitions (16 training layouts, 15,274 rows, 90/10 group-disjoint
split matching run_surrogate_checks.py) and serves /health and /score endpoints.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

_ARENA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ARENA_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_ARENA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _arena_env import DEFAULT_DATA_DIR  # noqa: E402
from run_surrogate_checks import eval_predictions, extract_tabular_numeric  # noqa: E402
from train_vpe_critic import load_jsonl  # noqa: E402


def _edit_text(rows: List[dict]) -> List[str]:
    out = []
    for r in rows:
        t = r["text"]
        idx = t.find("[EDIT_CMDS]")
        out.append(t[idx:] if idx >= 0 else t)
    return out


class GBDTScorerEngine:
    """Thread-safe 78-feature tabular GBDT + Edit-SVD surrogate."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        ddir = Path(data_dir or DEFAULT_DATA_DIR).expanduser()
        train_files = [
            str(ddir / "seed_train_16.jsonl"),
            str(ddir / "arena_v1.jsonl"),
            str(ddir / "arena_v2.jsonl"),
            str(ddir / "arena_v3.jsonl"),
            str(ddir / "arena_v4.jsonl"),
        ]
        eval_file = str(ddir / "eval_unseen_4.jsonl")
        train_rows = load_jsonl(train_files)
        eval_rows = load_jsonl([eval_file])
        assert not (set(r["case_id"] for r in train_rows) & set(r["case_id"] for r in eval_rows))

        all_train_groups = sorted(set(str(r["group_id"]) for r in train_rows))
        rng = random.Random(42)
        rng.shuffle(all_train_groups)
        n_val_g = max(10, int(0.10 * len(all_train_groups)))
        val_g_set = set(all_train_groups[:n_val_g])
        tr_sub = [r for r in train_rows if str(r["group_id"]) not in val_g_set]

        X_tr_num = extract_tabular_numeric(tr_sub)
        X_ev_num = extract_tabular_numeric(eval_rows)

        self.vec = TfidfVectorizer(max_features=400, ngram_range=(1, 2), token_pattern=r"[A-Za-z0-9_\-\.\+]+")
        self.svd = TruncatedSVD(n_components=48, random_state=42)
        X_tr_txt = self.svd.fit_transform(self.vec.fit_transform(_edit_text(tr_sub)))
        X_ev_txt = self.svd.transform(self.vec.transform(_edit_text(eval_rows)))

        X_tr = np.hstack([X_tr_num, X_tr_txt])
        X_ev = np.hstack([X_ev_num, X_ev_txt])

        yf_tr = np.array([int(r["quality_failed"]) for r in tr_sub])
        yi_tr = np.array([int(r["strong_improve"]) for r in tr_sub])
        yd_tr = np.array([max(-15.0, min(15.0, float(r["delta_max_epe_nm"]))) for r in tr_sub])
        rew_tr = np.array([float(r["reward"]) for r in tr_sub])

        w_tr = []
        for r in tr_sub:
            st = str(r.get("stage") or "clip_5x5")
            bef = float(r.get("before_max_epe_nm") or 18.0)
            d_abs = abs(float(r.get("delta_max_epe_nm", 0.0)))
            if st == "full_window":
                w_tr.append(2.0)
            elif bef < 5.0 and d_abs < 0.05 and float(r["quality_failed"]) < 0.5:
                w_tr.append(0.25)
            else:
                w_tr.append(1.0)
        w_arr = np.asarray(w_tr, dtype=np.float64)

        self.clf_fail = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
        self.clf_fail.fit(X_tr, yf_tr, sample_weight=w_arr)

        self.clf_imp = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
        self.clf_imp.fit(X_tr, yi_tr, sample_weight=w_arr)

        feas_tr = yf_tr == 0
        self.reg_delta = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
        self.reg_delta.fit(X_tr[feas_tr], yd_tr[feas_tr], sample_weight=w_arr[feas_tr])

        self.reg_rew = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
        self.reg_rew.fit(X_tr, rew_tr, sample_weight=w_arr)

        pf_ev = self.clf_fail.predict_proba(X_ev)[:, 1]
        pi_ev = self.clf_imp.predict_proba(X_ev)[:, 1]
        pd_ev = self.reg_delta.predict(X_ev)
        rs_ev = self.reg_rew.predict(X_ev)

        self.offline_check = {
            "wall_s": round(time.perf_counter() - t0, 2),
            "n_train_tr_sub": len(tr_sub),
            "n_features": int(X_tr.shape[1]),
            "unseen_4_linear": eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=False),
            "unseen_4_ev": eval_predictions(eval_rows, pf_ev, pi_ev, pd_ev, rs_ev, use_ev=True),
        }
        print(
            "GBDT_OFFLINE_VERIFY:",
            json.dumps(
                {
                    "wall_s": self.offline_check["wall_s"],
                    "n_features": self.offline_check["n_features"],
                    "lin_top1": self.offline_check["unseen_4_linear"]["group_top1_hit_util"],
                    "ev_top1": self.offline_check["unseen_4_ev"]["group_top1_hit_util"],
                    "fail_auroc": self.offline_check["unseen_4_ev"]["fail_auroc"],
                    "fail_ece": self.offline_check["unseen_4_ev"]["fail_ece"],
                }
            ),
            flush=True,
        )

    def score_batch(self, texts: List[str], meta: Optional[List[dict]] = None) -> List[dict]:
        if not texts:
            return []
        rows = []
        for i, txt in enumerate(texts):
            m = meta[i] if (meta and i < len(meta)) else {}
            dom = m.get("domain")
            fam = m.get("pattern_family")
            stg = m.get("stage")
            if not dom:
                dm = re.search(r"domain=([a-zA-Z0-9_]+)", txt)
                dom = dm.group(1) if dm else "metal"
            if not fam:
                fm = re.search(r"family=([a-zA-Z0-9_]+)", txt)
                fam = fm.group(1) if fm else "very_dense"
            if not stg:
                sm = re.search(r"stage=([a-zA-Z0-9_]+)", txt)
                stg = sm.group(1) if sm else "full_window"
            rows.append({"text": txt, "domain": dom, "pattern_family": fam, "stage": stg})

        with self.lock:
            X_num = extract_tabular_numeric(rows)
            X_txt = self.svd.transform(self.vec.transform(_edit_text(rows)))
            X = np.hstack([X_num, X_txt])
            pf = self.clf_fail.predict_proba(X)[:, 1]
            pi = self.clf_imp.predict_proba(X)[:, 1]
            pd = self.reg_delta.predict(X)
            rs = self.reg_rew.predict(X)

        util = 0.50 * rs + 0.30 * pd - 3.00 * pf + 1.20 * pi
        ev = (1.0 - pf) * (np.maximum(0.0, pd) + 2.0 * pi) - 0.50 * (pf > 0.70).astype(np.float64)
        unc = pf * (1.0 - pf) + pi * (1.0 - pi)
        return [
            {
                "p_fail": round(float(pf[i]), 5),
                "p_imp": round(float(pi[i]), 5),
                "pred_delta": round(float(pd[i]), 4),
                "rank_score": round(float(rs[i]), 4),
                "utility": round(float(util[i]), 4),
                "ev_score": round(float(ev[i]), 4),
                "uncertainty": round(float(unc[i]), 5),
            }
            for i in range(len(texts))
        ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve 78-feature Tabular GBDT Surrogate over HTTP.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8796)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    engine = GBDTScorerEngine(data_dir=args.data_dir)
    if args.verify_only:
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: object) -> None:
            pass

        def _send(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ok": True, "tag": "GBDT_78feat", "offline_check": engine.offline_check})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body: Dict[str, object] = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/score":
                texts = body.get("texts") or []
                meta = body.get("meta")
                scores = engine.score_batch(texts, meta)  # type: ignore[arg-type]
                self._send(200, {"tag": "GBDT_78feat", "scores": scores})
            else:
                self._send(404, {"error": "not_found"})

    srv = HTTPServer((args.host, args.port), Handler)
    print(f"GBDT_SCORER_READY on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
