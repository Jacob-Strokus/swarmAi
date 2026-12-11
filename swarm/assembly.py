"""Assemble a swarm of specialized cyber agents.

The convenience layer that ties the three pieces together: pick specializations
from the registry, bind each to a brain via a backend, get a driveable `Swarm`.

    from swarm.assembly import assemble, local_backend, mock_backend

    swarm = assemble(["recon", "operator"])                      # offline (mock brains)
    swarm = assemble(["recon", "operator"], backend=local_backend())  # real local brains

A *backend* maps a specialization to the brain that powers it. `mock_backend`
runs everything offline; `local_backend` serves each specialization's minted
model tag from a local Ollama daemon.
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


__all__ = ["assemble", "mock_backend", "local_backend"]
