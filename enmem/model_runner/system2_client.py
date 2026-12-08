"""Heterogeneous System-2 LLM clients (OpenAI-compatible vLLM API & local HF CausalLM)."""

from __future__ import annotations

import json
import math
import time
import urllib.request
from abc import ABC, abstractmethod
from typing import Any


def parse_option_index(text: str, num_tools: int) -> int:
    """Extract first valid integer option index in [0, num_tools]; returns -1 on parse failure."""
    for tok in text.replace(":", " ").replace(".", " ").split():
        if tok.isdigit() and 0 <= int(tok) <= num_tools:
            return int(tok)
    return -1


class BaseSystem2Client(ABC):
    """Unified interface for swappable System-2 LLMs."""

    @abstractmethod
    def predict(self, prompt: str, num_tools: int, max_new_tokens: int = 16) -> dict[str, Any]:
        """Return dict with keys: pred, raw_text, prompt_tokens, latency_ms."""

    def complete_text(self, prompt: str, max_new_tokens: int = 16) -> str:
        """Return raw completion string for text-judging tasks (e.g. policy auditing)."""
        return str(self.predict(prompt, num_tools=1, max_new_tokens=max_new_tokens).get("raw_text", ""))


class OpenAICompatibleS2Client(BaseSystem2Client):
    """Zero-dependency HTTP client for OpenAI-compatible inference servers (e.g. vLLM/SGLang)."""

    def __init__(
        self,
        api_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        bypass_proxy: bool = True,
    ) -> None:
        self.api_url = api_url
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if bypass_proxy
            else urllib.request.build_opener()
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def predict(self, prompt: str, num_tools: int, max_new_tokens: int = 16) -> dict[str, Any]:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        data = self._post(payload)
        dt = (time.time() - t0) * 1000.0
        msg = data["choices"][0]["message"]
        text = (msg.get("content") or msg.get("reasoning") or "").strip()
        usage = data.get("usage", {})
        return {
            "pred": parse_option_index(text, num_tools),
            "raw_text": text,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "latency_ms": float(dt),
        }

    def query_top_logprobs(self, prompt: str, num_choices: int) -> list[float]:
        """Retrieve normalized top-k choice distribution for soft teacher distillation."""
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 2,
            "logprobs": True,
            "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        probs = [1e-4] * num_choices
        try:
            data = self._post(payload)
            lp_info = data["choices"][0].get("logprobs") or {}
            top_lp = lp_info["content"][0].get("top_logprobs") or [] if lp_info.get("content") else []
            for item in top_lp:
                tok = item["token"].strip()
                if tok.isdigit() and 0 <= int(tok) < num_choices:
                    probs[int(tok)] = max(probs[int(tok)], math.exp(item["logprob"]))
        except Exception:
            pass
        total = sum(probs)
        return [p / total for p in probs]


class HuggingFaceS2Client(BaseSystem2Client):
    """Local HuggingFace CausalLM runner supporting Qwen2 and Mistral chat models."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        local_files_only: bool = True,
        use_fast: bool = True,
        max_input_tokens: int = 3072,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only, use_fast=use_fast
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, local_files_only=local_files_only
        ).to(device)
        self.model.eval()

    def predict(self, prompt: str, num_tools: int, max_new_tokens: int = 6) -> dict[str, Any]:
        import torch

        msgs = [{"role": "user", "content": prompt}]
        txt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tokenizer(
            txt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens
        ).to(self.device)
        pt = int(inp["input_ids"].shape[1])
        t0 = time.time()
        with torch.no_grad():
            out_ids = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        dt = (time.time() - t0) * 1000.0
        text = self.tokenizer.decode(out_ids[0][pt:], skip_special_tokens=True).strip()
        del inp, out_ids
        return {
            "pred": parse_option_index(text, num_tools),
            "raw_text": text,
            "prompt_tokens": pt,
            "latency_ms": float(dt),
        }
