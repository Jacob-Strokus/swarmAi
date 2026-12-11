"""The stable of specialized cyber brains, at runtime.

A *brain* is a local fine-tuned model specialized for one cyber task (recon,
operator, triage, ...). A `Specialization` is that brain's runtime descriptor:
what it's for, the persona it reasons with, the action vocabulary it emits, and
the local model tag that serves it.

The training package (`training/cyberbrain`) *mints* these brains and publishes
each under its `model_tag`; this registry is how the swarm runtime *selects*
them. The `model_tag` is the only coupling between the two halves — train writes
it, runtime reads it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.actions import ActionSchema


@dataclass(frozen=True)
class Specialization:
    """Runtime descriptor for one specialized cyber brain."""

    name: str
    """Short id, e.g. 'recon'. Used as the registry key and default agent name."""

    description: str
    """One line: what this specialist is good at."""

    persona: str
    """System-prompt persona — the tradecraft framing the brain reasons with."""

    actions: ActionSchema
    """The action vocabulary this specialist is allowed to emit."""

    model_tag: str
    """Local model tag that serves this brain (e.g. 'swarmai/recon:7b'), as
    published by the training pipeline. Consumed by LocalBrainProvider."""

    base_model: str = "zephyr:7b-beta"
    """Provenance: the base the brain was fine-tuned from."""


class BrainRegistry:
    """A mutable collection of available specializations, keyed by name."""

    def __init__(self, specs: list[Specialization] | None = None) -> None:
        self._specs: dict[str, Specialization] = {}
        for s in specs or []:
            self.register(s)

    def register(self, spec: Specialization) -> None:
        if spec.name in self._specs:
            raise ValueError(f"specialization '{spec.name}' already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> Specialization:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(
                f"no specialization '{name}'; available: {self.names()}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._specs)

    def all(self) -> list[Specialization]:
        return [self._specs[n] for n in self.names()]

    def select(self, names: list[str]) -> list[Specialization]:
        """Pick a subset by name — the roster for a swarm."""
        return [self.get(n) for n in names]

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)
