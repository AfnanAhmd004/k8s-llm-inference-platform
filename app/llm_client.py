"""Minimal client for a vLLM OpenAI-compatible server.

Kept free of Streamlit so it can be unit-tested and reused by scripts.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterator

import httpx

DEFAULT_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")


@dataclass
class GenerationConfig:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 512
    stop: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")


def build_messages(system_prompt: str, history: list[dict]) -> list[dict]:
    """Prepend an optional system prompt and drop empty or malformed turns."""
    messages: list[dict] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    for turn in history:
        role, content = turn.get("role"), (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    return messages


def parse_sse_line(line: str) -> str | None:
    """Return the text delta in one server-sent-events line, '' for no text, None at [DONE]."""
    line = line.strip()
    if not line.startswith("data:"):
        return ""
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return None
    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        return ""
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("delta") or {}).get("content") or ""


class VLLMClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, api_key: str | None = None,
                 timeout: float = 120.0, transport: httpx.BaseTransport | None = None):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, headers=headers,
                                  timeout=timeout, transport=transport)

    def health(self) -> bool:
        """vLLM serves /health at the server root, outside /v1."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            return self._http.get(f"{root}/health").status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        resp = self._http.get("/models")
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]

    def stream_chat(self, model: str, messages: list[dict],
                    config: GenerationConfig | None = None) -> Iterator[str]:
        config = config or GenerationConfig()
        config.validate()
        body = {
            "model": model,
            "messages": messages,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
            "stream": True,
        }
        if config.stop:
            body["stop"] = config.stop
        with self._http.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                delta = parse_sse_line(line)
                if delta is None:
                    break
                if delta:
                    yield delta

    def close(self) -> None:
        self._http.close()
