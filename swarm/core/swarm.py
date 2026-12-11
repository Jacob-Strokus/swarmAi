"""The swarm: specialists formed into a cooperating team, driven by a harness.

swarmAI builds the swarm; it does not own the environment or the episode loop.
The pattern is inversion of control: an external harness (the swarm-lab range)
owns the loop and calls `observe()` then `decide()` each step —

    swarm = Swarm.assemble(specs, backend)
    obs = range.reset()
    while not done:
        swarm.observe(obs)
        actions = await swarm.decide(mission)   # {agent_name: Action}
        obs, done = range.apply(actions)        # range lives in swarm-lab

Each step, every agent decides one action given the current observation and a
snapshot of peer activity from the shared blackboard. Agents coordinate *across*
steps: an action posted this step is visible to peers on the next, so the team
divides the topology instead of duplicating work. The blackboard is also the
telemetry the harness reads back.
"""
from __future__ import annotations

import asyncio
from typing import Callable

from ..brains.registry import Specialization
from ..providers.base import LLMProvider
from .actions import Action
from .agent import Agent, Decision
from .blackboard import Blackboard, Entry
from .mission import Mission

#: How a specialization is bound to a brain. mock/local backends build these.
BrainBackend = Callable[[Specialization], LLMProvider]


class Swarm:
    def __init__(self, agents: list[Agent]) -> None:
        if not agents:
            raise ValueError("A swarm needs at least one agent.")
        self.agents = agents
        self.blackboard = Blackboard()
        self._observation: object = None
        self._round = 0

    @classmethod
    def assemble(cls, specs: list[Specialization], backend: BrainBackend) -> "Swarm":
        """Build a swarm by binding each specialization to a brain."""
        if not specs:
            raise ValueError("assemble() needs at least one specialization.")
        return cls([Agent(spec, backend(spec)) for spec in specs])

    @property
    def roster(self) -> list[str]:
        return [a.name for a in self.agents]

    def observe(self, observation: object) -> None:
        """Make the harness's current observation available to all agents."""
        self._observation = observation

    async def decide(self, mission: Mission) -> dict[str, Action]:
        """Run one swarm turn: every agent emits one action, posted to the board.

        Returns the valid actions keyed by agent name. Invalid decisions (the
        brain failed even after a repair) are posted as tagged entries and
        omitted from the returned mapping.
        """
        self._round += 1
        peer_ctx = self.blackboard.render(limit=20)
        decisions: list[Decision] = await asyncio.gather(
            *(
                a.decide(self._observation, mission=mission, peer_context=peer_ctx)
                for a in self.agents
            )
        )

        actions: dict[str, Action] = {}
        for d in decisions:
            if d.valid and d.action is not None:
                actions[d.agent] = d.action
                await self.blackboard.post(
                    Entry(
                        author=d.agent,
                        kind="action",
                        content=d.action.to_json(),
                        round=self._round,
                    )
                )
            else:
                await self.blackboard.post(
                    Entry(
                        author=d.agent,
                        kind="invalid",
                        content="failed to produce a valid action",
                        round=self._round,
                        tags=("invalid",),
                    )
                )
        return actions

    def transcript(self) -> list[dict]:
        """The full blackboard as plain dicts — the run's audit trail."""
        return [e.__dict__ for e in self.blackboard.snapshot()]
