"""Deterministic offline brain.

Lets the whole swarm run with zero model serving and zero network — used by
tests, demos, and CI. It emits a well-formed JSON action so the agent's
reason → emit → validate loop is exercised end to end without a real brain.
"""
from __future__ import annotations

import json

from .base import Completion, LLMProvider, Message


class MockProvider(LLMProvider):
    """A stand-in brain that returns a schema-shaped action deterministically.

    It reads the action vocabulary the agent advertised in the system prompt
    (one `- Name(params)` line per action) and echoes the first action with
    placeholder params, so parsing and validation succeed offline.
    """

    name = "mock"

    def __init__(self, persona: str = "analyst") -> None:
        self.persona = persona

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        **kwargs,
    ) -> Completion:
        system = next((m.content for m in messages if m.role == "system"), "")
        action = _first_action(system)
        body = (
            "Reasoning: offline mock brain selecting the first valid action.\n"
            + json.dumps(action)
        )
        return Completion(content=body, usage={"input_tokens": 0, "output_tokens": len(body)})


def _first_action(system_prompt: str) -> dict:
    """Parse the first '- Name(p1, p2)' line from the advertised schema."""
    for line in system_prompt.splitlines():
        line = line.strip()
        if line.startswith("- ") and "(" in line and line.endswith(")"):
            name, _, rest = line[2:].partition("(")
            params = [p.strip() for p in rest[:-1].split(",") if p.strip()]
            return {"action": name.strip(), "params": {p: f"mock-{p}" for p in params}}
    # No schema advertised — return a harmless no-op shape.
    return {"action": "NoOp", "params": {}}
