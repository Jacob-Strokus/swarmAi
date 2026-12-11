"""Provider registry + environment-driven factory.

    from swarm.providers import get_provider
    llm = get_provider()                       # $SWARM_PROVIDER, default "mock"
    llm = get_provider("local", model="swarmai/recon:7b")
    llm = get_provider("anthropic")            # or "openai" — frontier escalation path

Providers: `local` (specialized brains via Ollama) and `mock` (offline) are the
defaults; `anthropic` / `openai` are an optional frontier escalation path for
hard scenarios (needs the `frontier` extra + an API key). Note the frontier
*teacher* used to generate training data is separate and lives in the training
package.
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
    if name in ("anthropic", "openai"):
        from .frontier import FRONTIER_PROVIDERS  # lazy: avoids httpx unless used

        return FRONTIER_PROVIDERS[name](**kwargs)
    raise ValueError(
        f"Unknown provider '{name}'. Known: ['local', 'mock', 'anthropic', 'openai']"
    )


__all__ = ["Completion", "LLMProvider", "Message", "MockProvider", "get_provider"]
