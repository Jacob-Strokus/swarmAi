"""cyberbrain — the pipeline that mints a stable of specialized cyber brains.

dataset generation -> QLoRA fine-tune -> publish as a local Ollama tag that the
swarm runtime imports. Pure-python parts (specs, dataset) have no heavy deps; the
fine-tune step needs the `train` extra and a GPU.
"""
from .dataset import build_dataset, mock_teacher, write_jsonl
from .specs import SpecializationSpec

__all__ = ["SpecializationSpec", "build_dataset", "mock_teacher", "write_jsonl"]
