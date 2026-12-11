"""Provider registry + environment-driven factory.

    from swarm.providers import get_provider
    llm = get_provider()                       # $SWARM_PROVIDER, default "mock"
    llm = get_provider("local", model="swarmai/recon:7b")

Two concrete providers ship with the runtime: `local` (specialized brains served
via Ollama) and `mock` (offline). Frontier providers are intentionally not part
of the runtime — a specialized-brain swarm runs on local models; data-generation
against a teacher model lives in the training package.
"""
from __future__ import annotations

import os

from .base import Completion, LLMProvider, Message
from .mock import MockProvider


def get_provider(name: str | None = None, **kwargs) -> LLMProvider:
    name = (name or os.environ.get("SWARM_PROVIDER", "mock")).lower()
    if name == "mock":
        return MockProvider(**kwargs)
    if name == "local":
        from .local import LocalBrainProvider  # lazy: avoids httpx unless used

        return LocalBrainProvider(**kwargs)
    raise ValueError(f"Unknown provider '{name}'. Known: ['local', 'mock']")


__all__ = ["Completion", "LLMProvider", "Message", "MockProvider", "get_provider"]
