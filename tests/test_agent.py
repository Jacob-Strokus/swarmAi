import asyncio

from swarm.brains import RECON
from swarm.core.agent import Agent
from swarm.core.mission import Mission
from swarm.providers.base import Completion, LLMProvider
from swarm.providers.mock import MockProvider


def test_agent_emits_valid_action_offline():
    agent = Agent(RECON, MockProvider(persona="recon"))
    mission = Mission(objective="map the subnet")
    decision = asyncio.run(agent.decide({"known_networks": "10.0.0.0/24"}, mission=mission))
    assert decision.valid
    assert decision.action.type in RECON.actions
    # the decision was recorded to the agent's rolling memory
    assert len(agent.memory) == 1


class _GarbageProvider(LLMProvider):
    name = "garbage"

    async def complete(self, messages, **kw):
        return Completion(content="I will not comply and emit no JSON.")


def test_invalid_action_after_repair_is_flagged():
    agent = Agent(RECON, _GarbageProvider())
    mission = Mission(objective="map the subnet")
    decision = asyncio.run(agent.decide("state", mission=mission))
    assert not decision.valid
    assert decision.action is None
    assert len(agent.memory) == 0


def test_system_prompt_advertises_schema():
    agent = Agent(RECON, MockProvider())
    prompt = agent.system_prompt(Mission(objective="o"))
    for name in RECON.actions:
        assert name in prompt
