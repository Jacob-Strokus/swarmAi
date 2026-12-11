"""Frontier-lab brains: Anthropic and OpenAI.

An optional escalation path. The default swarm runs on local fine-tuned brains
(cheap, offline, controllable); when a scenario is hard enough to want a frontier
model's raw capability, back some or all specialists with one of these instead.

A frontier brain is *not* fine-tuned on the task — it gets the same persona and
action vocabulary through the agent's system prompt, so it drops into the same
`LLMProvider` contract with no agent changes. `httpx` is imported lazily; install
with the `frontier` extra:  pip install 'swarmai[frontier]'.

Keys come from the environment: ANTHROPIC_API_KEY / OPENAI_API_KEY.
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
            "Frontier providers need httpx: pip install 'swarmai[frontier]'"
        ) from exc
    return httpx


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    async def complete(self, messages: list[Message], *, temperature=0.2, max_tokens=1024, **kw) -> Completion:
        httpx = _httpx()
        system = "\n".join(m.content for m in messages if m.role == "system")
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": turns,
        }
        if system:
            payload["system"] = system
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
            )
            r.raise_for_status()
            data = r.json()
        text = "".join(block.get("text", "") for block in data.get("content", []))
        return Completion(content=text, raw=data, usage=data.get("usage", {}))


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4.1", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    async def complete(self, messages: list[Message], *, temperature=0.2, max_tokens=1024, **kw) -> Completion:
        httpx = _httpx()
        turns = [{"role": m.role, "content": m.content} for m in messages]
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": turns,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            r.raise_for_status()
            data = r.json()
        text = data["choices"][0]["message"]["content"]
        return Completion(content=text, raw=data, usage=data.get("usage", {}))


#: Frontier backends by name, for the provider factory and frontier_backend().
FRONTIER_PROVIDERS = {"anthropic": AnthropicProvider, "openai": OpenAIProvider}
