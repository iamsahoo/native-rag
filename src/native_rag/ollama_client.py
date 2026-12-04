"""Minimal Ollama HTTP client (embeddings + chat) using only the stdlib."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

REQUEST_TIMEOUT = 600  # seconds; local models can be slow on first load


def ollama_base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return "http://localhost:11434"
    if "://" in host:
        return host.rstrip("/")
    return "http://" + host.rstrip("/")


def _post(base_url: str, path: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url + path,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            message = json.loads(raw).get("error")
        except (ValueError, AttributeError):
            message = None
        if message:
            raise RuntimeError(message) from None
        text = raw.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ollama {exc.code} {exc.reason}: {text}") from None
    return json.loads(data)


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str | None = None):
        self.model = model
        self.base_url = base_url or ollama_base_url()

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        if not vectors:
            raise RuntimeError("no embeddings found in the response")
        return vectors[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        parsed = _post(
            self.base_url, "/api/embed", {"model": self.model, "input": texts}
        )
        if parsed.get("error"):
            raise RuntimeError(parsed["error"])
        embeddings = parsed.get("embeddings") or []
        if not embeddings:
            raise RuntimeError("no embeddings found in the response")
        return embeddings


def default_chat(model: str, system: str, user: str) -> str:
    parsed = _post(
        ollama_base_url(),
        "/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 300},
        },
    )
    if parsed.get("error"):
        raise RuntimeError(parsed["error"])
    return (parsed.get("message") or {}).get("content", "")
