"""Assemble a swarm of specialized cyber agents.

The convenience layer that ties the three pieces together: pick specializations
from the registry, bind each to a brain via a backend, get a driveable `Swarm`.

    from swarm.assembly import assemble, local_backend, mock_backend

    swarm = assemble(["recon", "operator"])                      # offline (mock brains)
    swarm = assemble(["recon", "operator"], backend=local_backend())    # real local brains
    swarm = assemble(["recon", "operator"], backend=frontier_backend("anthropic"))  # frontier

A *backend* maps a specialization to the brain that powers it. `mock_backend`
runs everything offline; `local_backend` serves each specialization's minted
model tag from a local Ollama daemon; `frontier_backend` powers the swarm with a
frontier lab model instead. `mixed_backend` routes per specialization — e.g.
local brains for routine specialists, a frontier model for the hard one.
"""
from __future__ import annotations

from .brains import BrainRegistry, Specialization, default_registry
from .core.swarm import BrainBackend, Swarm
from .providers.mock import MockProvider


def mock_backend() -> BrainBackend:
    """Every specialization gets the deterministic offline brain."""
    return lambda spec: MockProvider(persona=spec.name)


def local_backend(host: str | None = None) -> BrainBackend:
    """Each specialization is served by its minted local model tag via Ollama."""
    from .providers.local import LocalBrainProvider  # lazy: avoids httpx unless used

    return lambda spec: LocalBrainProvider(spec.model_tag, host=host)


def frontier_backend(provider: str = "anthropic", model: str | None = None, **kwargs) -> BrainBackend:
    """Power every specialist with a frontier lab model (`anthropic` | `openai`).

    The frontier model is not fine-tuned on the task; it receives the
    specialization's persona and action vocabulary through the agent's system
    prompt. Needs the `frontier` extra and an API key.
    """
    from .providers.frontier import FRONTIER_PROVIDERS  # lazy: avoids httpx unless used

    if provider not in FRONTIER_PROVIDERS:
        raise ValueError(f"frontier provider must be one of {sorted(FRONTIER_PROVIDERS)}")
    cls = FRONTIER_PROVIDERS[provider]
    opts = {**kwargs}
    if model is not None:
        opts["model"] = model
    return lambda spec: cls(**opts)


def mixed_backend(default: BrainBackend, overrides: dict[str, BrainBackend]) -> BrainBackend:
    """Route per specialization: `overrides[name]` if present, else `default`.

    e.g. mixed_backend(local_backend(), {"operator": frontier_backend("anthropic")})
    runs routine specialists on local brains and the operator on a frontier model.
    """
    return lambda spec: overrides.get(spec.name, default)(spec)


def assemble(
    names: list[str],
    *,
    backend: BrainBackend | None = None,
    registry: BrainRegistry | None = None,
) -> Swarm:
    """Build a driveable swarm from named specializations.

    Defaults to the built-in roster and the offline mock backend, so this runs
    with no models and no network. Pass `local_backend()` to use real brains.
    """
    registry = registry or default_registry()
    backend = backend or mock_backend()
    specs: list[Specialization] = registry.select(names)
    return Swarm.assemble(specs, backend)


__all__ = ["assemble", "mock_backend", "local_backend", "frontier_backend", "mixed_backend"]
