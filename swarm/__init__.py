"""swarmAI — realistic, cyber-specialized agents from local fine-tuned brains,
formed into swarms.

Build a swarm:

    from swarm import assemble, local_backend
    swarm = assemble(["recon", "operator"], backend=local_backend())

Drive it from a harness (e.g. the swarm-lab range):

    swarm.observe(observation)
    actions = await swarm.decide(mission)
"""
from .assembly import assemble, frontier_backend, local_backend, mixed_backend, mock_backend
from .brains import BrainRegistry, Specialization, default_registry
from .core import Action, Agent, Blackboard, Entry, Mission, Swarm
from .providers import get_provider

__version__ = "0.2.0"
__all__ = [
    "assemble",
    "local_backend",
    "frontier_backend",
    "mixed_backend",
    "mock_backend",
    "BrainRegistry",
    "Specialization",
    "default_registry",
    "Action",
    "Agent",
    "Blackboard",
    "Entry",
    "Mission",
    "Swarm",
    "get_provider",
]
