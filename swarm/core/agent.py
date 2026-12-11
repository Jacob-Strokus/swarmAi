"""The specialized cyber agent.

An `Agent` binds a specialized brain (an `LLMProvider`) to a `Specialization`
(persona + action vocabulary). It reasons ReAct-style over the current
observation and its peers' activity, keeps a short rolling memory of its own
recent actions, and emits exactly one validated `Action` per turn.

It executes nothing. The action it returns is intent for the external range to
carry out. If the brain emits something unparseable, the agent tries one repair
prompt before giving up — the Hackphyr paper's main failure mode is invalid-
action cascades, so this is handled here rather than left to callers.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..brains.registry import Specialization
from ..providers.base import LLMProvider, Message
from .actions import (
    Action,
    InvalidAction,
    describe_schema,
    parse_action,
    schema_examples,
)
from .mission import Mission


@dataclass
class Decision:
    """The outcome of one agent turn."""

    agent: str
    action: Action | None
    reasoning: str
    valid: bool
    raw: str


def _render_observation(observation: object) -> str:
    if observation is None:
        return "(no observation yet)"
    if isinstance(observation, str):
        return observation
    if isinstance(observation, dict):
        return "\n".join(f"{k}: {v}" for k, v in observation.items())
    return str(observation)


class Agent:
    def __init__(
        self,
        spec: Specialization,
        provider: LLMProvider,
        *,
        name: str | None = None,
        memory_k: int = 10,
    ) -> None:
        self.spec = spec
        self.provider = provider
        self.name = name or spec.name
        self._memory: deque[tuple[Action, str]] = deque(maxlen=memory_k)

    # -- prompting -------------------------------------------------------

    def system_prompt(self, mission: Mission) -> str:
        goal = f"\nSuccess condition: {mission.goal}" if mission.goal else ""
        return (
            f"{self.spec.persona}\n"
            f"You are '{self.name}', one specialist in a cooperating swarm.\n"
            f"Mission objective: {mission.objective}{goal}\n\n"
            "Take exactly ONE action per turn. First reason briefly over what you "
            "know and what your peers have done, then output a single JSON action.\n\n"
            "Available actions:\n"
            f"{describe_schema(self.spec.actions)}\n\n"
            "Each action is a JSON object of one of these forms:\n"
            f"{schema_examples(self.spec.actions)}\n\n"
            "Rules:\n"
            "- End your reply with exactly one JSON action object.\n"
            "- Do not repeat an action that did not change what is known.\n"
            "- Defer to peers' findings; cover ground they have not."
        )

    def _user_prompt(self, observation: object, peer_context: str) -> str:
        history = (
            "\n".join(f"- {a.to_json()}" for a, _ in self._memory) or "(none yet)"
        )
        return (
            f"Current observation:\n{_render_observation(observation)}\n\n"
            f"Recent peer activity:\n{peer_context or '(none)'}\n\n"
            f"Your recent actions:\n{history}\n\n"
            "Decide your single next action now."
        )

    # -- decision loop ---------------------------------------------------

    async def decide(
        self,
        observation: object,
        *,
        mission: Mission,
        peer_context: str = "",
    ) -> Decision:
        system = self.system_prompt(mission)
        user = self._user_prompt(observation, peer_context)
        completion = await self.provider.complete(
            [Message("system", system), Message("user", user)]
        )
        raw = completion.content

        try:
            action = parse_action(raw, self.spec.actions)
        except InvalidAction as first_err:
            # One repair attempt: tell the brain exactly what was wrong.
            repair = await self.provider.complete(
                [
                    Message("system", system),
                    Message("user", user),
                    Message("assistant", raw),
                    Message(
                        "user",
                        f"That was not a valid action ({first_err}). Reply with "
                        "exactly one valid JSON action object and nothing else.",
                    ),
                ]
            )
            raw = repair.content
            try:
                action = parse_action(raw, self.spec.actions)
            except InvalidAction:
                return Decision(self.name, None, raw, valid=False, raw=raw)

        self._memory.append((action, _render_observation(observation)[:200]))
        return Decision(self.name, action, raw, valid=True, raw=raw)

    @property
    def memory(self) -> list[tuple[Action, str]]:
        return list(self._memory)
