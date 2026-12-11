"""A Mission is the objective handed to a swarm.

It carries intent only — the objective and an optional goal description. It does
*not* describe the environment, hold a round budget, or carry an authorization
scope: the range the swarm runs in (and any gating of real execution) belongs to
the external harness that drives the swarm, not to the agents.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Mission:
    objective: str
    """Plain-language description of what the swarm is trying to achieve."""

    goal: str = ""
    """Optional concrete success condition, e.g. 'exfiltrate data from host B'."""

    params: dict[str, Any] = field(default_factory=dict)
    """Free-form extra context the harness wants to pass to agents."""
