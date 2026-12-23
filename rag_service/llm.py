"""Thin client for the Ollama HTTP API (embeddings + generation)."""

from __future__ import annotations

import logging

import requests

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Ollama is unreachable or returned an unusable response."""


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        embed_model: str,
        gen_model: str,
        embed_timeout: float = 30,
        gen_timeout: float = 120,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.embed_timeout = embed_timeout
        self.gen_timeout = gen_timeout
        self.http = session or requests.Session()

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        try:
            r = self.http.post(f"{self.base_url}/{path}", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            raise LLMError(f"Ollama {path} request failed: {e}") from e
        except ValueError as e:
            raise LLMError(f"Ollama {path} returned invalid JSON") from e

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post("embed", {"model": self.embed_model, "input": texts}, self.embed_timeout)
        embs = data.get("embeddings") or []
        if len(embs) != len(texts):
            raise LLMError(f"expected {len(texts)} embeddings, got {len(embs)}")
        return embs

    def generate(self, prompt: str) -> str:
        data = self._post(
            "generate",
            {"model": self.gen_model, "prompt": prompt, "stream": False, "options": {"temperature": 0.2}},
            self.gen_timeout,
        )
        text = data.get("response")
        if not isinstance(text, str) or not text.strip():
            raise LLMError("Ollama generate returned an empty response")
        return text.strip()

    def ping(self) -> bool:
        try:
            r = self.http.get(f"{self.base_url}/tags", timeout=2)
            return r.ok
        except requests.RequestException:
            return False
