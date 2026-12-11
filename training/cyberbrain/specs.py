"""What to mint: a SpecializationSpec describes one cyber brain to fine-tune.

One spec in, one specialized local brain out. The spec carries everything the
pipeline needs — the task framing, the action vocabulary the brain must learn to
emit, the base model, the QLoRA hyperparameters, and the Ollama tag to publish
under. That `output_tag` is the handshake with the runtime: it must match the
`model_tag` of the matching `Specialization` in `swarm/brains/roster.py`.

Defaults follow the Hackphyr recipe (Zephyr-7B base, QLoRA r=4 / alpha=32,
2 epochs, lr 2e-4).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SpecializationSpec:
    # --- identity / task ------------------------------------------------
    name: str
    description: str
    persona: str
    actions: dict[str, list[str]]
    """Action name -> required param keys. The vocabulary the brain must emit."""

    # --- model provenance / publish ------------------------------------
    base_model: str = "HuggingFaceH4/zephyr-7b-beta"
    output_tag: str = "swarmai/brain:7b"
    """Ollama tag to publish; must match the runtime Specialization.model_tag."""

    # --- dataset sizes (Hackphyr NetSecData proportions) ---------------
    n_understanding: int = 1080
    n_valid: int = 450
    n_good: int = 113

    # --- QLoRA hyperparameters (Hackphyr defaults) ---------------------
    lora_r: int = 4
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    epochs: int = 2
    learning_rate: float = 2e-4
    max_seq_len: int = 2048
    batch_size: int = 1
    grad_accum: int = 2

    # --- data-generation knobs -----------------------------------------
    n_states: int = 18
    """Distinct synthetic environment states to draw questions from."""
    questions_per_state: int = field(default=20)

    @classmethod
    def from_yaml(cls, path: str) -> "SpecializationSpec":
        import yaml  # train extra; lazy so pure-python callers don't need it

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls(**data)

    def action_schema_text(self) -> str:
        return "\n".join(
            f"- {name}({', '.join(params)})" for name, params in self.actions.items()
        )
