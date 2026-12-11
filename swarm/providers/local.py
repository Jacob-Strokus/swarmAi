"""Local specialized-brain provider.

Serves a minted cyber brain from a local Ollama daemon — the runtime side of the
train → serve → import loop. The training pipeline publishes each brain under an
Ollama tag (e.g. `swarmai/recon:7b`); this provider loads it by that tag.

`httpx` is imported lazily so the core package and the mock-driven tests never
require it. Install with the `local` extra:  pip install 'swarmai[local]'.

Why local-only here: specialized brains are small (7B, single-GPU) and the value
is cost / offline operation / control, not frontier capability. The teacher model
that *generates* training data is a separate concern and lives in the training
package, not in the runtime.
"""
from __future__ import annotations

import os
from typing import Any

from .base import Completion, LLMProvider, Message


def _httpx():
    try:
        import httpx  # noqa: WPS433 (lazy import by design)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "The local brain provider needs httpx: pip install 'swarmai[local]'"
        ) from exc
    return httpx


class LocalBrainProvider(LLMProvider):
    """An agent's brain, served locally via Ollama's chat API."""

    name = "local"

    def __init__(self, model: str, host: str | None = None) -> None:
        if not model:
            raise ValueError("LocalBrainProvider requires a model tag")
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Completion:
        httpx = _httpx()
        turns = [{"role": m.role, "content": m.content} for m in messages]
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": turns,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
            )
            r.raise_for_status()
            data = r.json()
        return Completion(content=data["message"]["content"], raw=data)
