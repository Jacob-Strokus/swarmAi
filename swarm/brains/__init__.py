"""The specialized-brain layer: descriptors + registry + default roster."""
from .registry import BrainRegistry, Specialization
from .roster import DEFAULT_SPECIALIZATIONS, OPERATOR, RECON, TRIAGE, default_registry

__all__ = [
    "BrainRegistry",
    "Specialization",
    "DEFAULT_SPECIALIZATIONS",
    "OPERATOR",
    "RECON",
    "TRIAGE",
    "default_registry",
]
