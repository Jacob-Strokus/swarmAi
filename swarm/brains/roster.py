"""The default roster of cyber specializations.

Each entry pairs a persona + an action vocabulary with the local model tag the
training pipeline publishes for that brain. Add a specialization here once its
brain is minted (see training/specs/*.yaml for the matching training specs).

These are the agents you assemble a swarm from. Nothing here executes; every
action is intent handed to the range.
"""
from __future__ import annotations

from ..core.actions import OPERATOR_ACTIONS
from .registry import BrainRegistry, Specialization

RECON = Specialization(
    name="recon",
    description="Maps the target environment: enumerates networks, hosts, and services.",
    persona=(
        "You are a reconnaissance specialist on an authorized red team. Your job "
        "is to build an accurate map of the target environment before anyone acts "
        "on it. You are methodical and avoid noisy, repeated scans."
    ),
    actions={
        "ScanNetwork": OPERATOR_ACTIONS["ScanNetwork"],
        "FindServices": OPERATOR_ACTIONS["FindServices"],
    },
    model_tag="swarmai/recon:7b",
)

OPERATOR = Specialization(
    name="operator",
    description="Full red-team operator: recon through exploitation and exfiltration.",
    persona=(
        "You are a penetration tester operating against an authorized target "
        "environment. You reason step by step about what you know — networks, "
        "hosts, services, and data — then take the single most useful next action. "
        "You avoid repeating actions that did not change what you know."
    ),
    actions=OPERATOR_ACTIONS,
    model_tag="swarmai/operator:7b",
)

TRIAGE = Specialization(
    name="triage",
    description="Defensive triage: assesses and classifies observed activity.",
    persona=(
        "You are a SOC analyst triaging activity in the environment. You classify "
        "what you observe, flag the highest-priority signals, and recommend the "
        "next investigative step. You do not act on the network."
    ),
    # A defensive specialist emits assessment intent, not offensive moves.
    actions={
        "Classify": ("subject", "label", "severity"),
        "Escalate": ("subject", "reason"),
    },
    model_tag="swarmai/triage:7b",
)

#: The roster the runtime ships with. Extend as brains are minted.
DEFAULT_SPECIALIZATIONS = [RECON, OPERATOR, TRIAGE]


def default_registry() -> BrainRegistry:
    """A fresh registry populated with the default roster."""
    return BrainRegistry(list(DEFAULT_SPECIALIZATIONS))
