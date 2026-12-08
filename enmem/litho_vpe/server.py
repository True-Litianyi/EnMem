"""HTTP Advisor Server for mounting EnMem-VPE-435M onto OPC agents and Litho-Arena."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from enmem.litho_vpe.model import EnMemVPEAdvisor


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve EnMem-VPE-435M black-box OPC advisor.")
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint (.pt/.safetensors) or HF repo/file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--decision-rule", choices=["ev", "linear"], default="ev")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    lock = threading.Lock()
    state = {
        "advisor": EnMemVPEAdvisor(
            args.ckpt,
            local_files_only=args.local_files_only,
            decision_rule=args.decision_rule,
        ),
        "ckpt": str(args.ckpt),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                with lock:
                    adv = state["advisor"]
                    self._send(200, {"ok": True, "tag": adv.tag, "ckpt": state["ckpt"], "device": str(adv.device)})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/score":
                rule = body.get("decision_rule")
                with lock:
                    adv = state["advisor"]
                    scores = adv.score_candidates(body.get("texts") or [], decision_rule=rule)
                    tag = adv.tag
                best_idx = max(range(len(scores)), key=lambda i: scores[i]["utility"]) if scores else -1
                self._send(200, {"tag": tag, "best_idx": best_idx, "scores": scores})
            elif self.path == "/reload":
                new_ckpt = str(body.get("ckpt") or "")
                if not new_ckpt:
                    self._send(400, {"ok": False, "error": "missing ckpt"})
                    return
                with lock:
                    adv = EnMemVPEAdvisor(
                        new_ckpt,
                        local_files_only=args.local_files_only,
                        decision_rule=str(body.get("decision_rule") or args.decision_rule),
                    )
                    state["advisor"] = adv
                    state["ckpt"] = new_ckpt
                    payload = {"ok": True, "tag": adv.tag, "ckpt": new_ckpt, "device": str(adv.device)}
                self._send(200, payload)
            else:
                self._send(404, {"error": "not_found"})

    srv = HTTPServer((args.host, args.port), Handler)
    print(f"EnMem-VPE ready at http://{args.host}:{args.port} (tag={state['advisor'].tag})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
