import asyncio

import pytest

from swarm import assemble, frontier_backend, mixed_backend
from swarm.assembly import local_backend
from swarm.brains import OPERATOR, RECON
from swarm.providers import get_provider
from swarm.providers.frontier import AnthropicProvider, OpenAIProvider


def test_get_provider_knows_frontier():
    a = get_provider("anthropic", model="claude-sonnet-5-5")
    assert isinstance(a, AnthropicProvider)
    assert a.model == "claude-sonnet-5-5"
    assert isinstance(get_provider("openai"), OpenAIProvider)


def test_get_provider_rejects_unknown():
    with pytest.raises(ValueError):
        get_provider("gemini")


def test_frontier_backend_builds_provider_per_spec():
    backend = frontier_backend("openai", model="gpt-4.1")
    provider = backend(RECON)
    assert isinstance(provider, OpenAIProvider)
    assert provider.model == "gpt-4.1"


def test_frontier_backend_validates_provider_name():
    with pytest.raises(ValueError):
        frontier_backend("not-a-lab")


def test_mixed_backend_routes_by_specialization():
    # routine specialists -> local; the operator -> frontier
    backend = mixed_backend(local_backend(), {"operator": frontier_backend("anthropic")})
    assert backend(OPERATOR).name == "anthropic"
    assert backend(RECON).name == "local"


def test_frontier_swarm_assembles():
    # No network: just prove a frontier-backed swarm is constructable.
    swarm = assemble(["recon", "operator"], backend=frontier_backend("anthropic"))
    assert swarm.roster == ["recon", "operator"]
    assert all(a.provider.name == "anthropic" for a in swarm.agents)
