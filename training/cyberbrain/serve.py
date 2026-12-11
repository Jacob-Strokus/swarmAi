"""Serve step — publish a minted brain as a local Ollama tag.

Writes an Ollama Modelfile that bakes the specialization's persona into the model
as its system prompt, then (if the `ollama` CLI is present) runs `ollama create`
so the brain is importable by the runtime's LocalBrainProvider under
`spec.output_tag`. That tag is the handshake back to `swarm/brains/roster.py`.

For a LoRA adapter you'll usually merge + convert to GGUF (llama.cpp) first; this
emits a Modelfile that references the converted weights and documents that step.
"""
from __future__ import annotations

import os
import shutil
import subprocess

from .specs import SpecializationSpec

MODELFILE_TEMPLATE = """# Minted by cyberbrain for specialization: {name}
# Base: {base_model}
FROM {weights}

SYSTEM \"\"\"{persona}\"\"\"

PARAMETER temperature 0.2
PARAMETER num_ctx {ctx}
"""


def write_modelfile(spec: SpecializationSpec, weights: str, out_dir: str) -> str:
    """Write a Modelfile for `spec` pointing at `weights` (a GGUF file or a base
    model name). Returns the Modelfile path."""
    os.makedirs(out_dir, exist_ok=True)
    content = MODELFILE_TEMPLATE.format(
        name=spec.name,
        base_model=spec.base_model,
        weights=weights,
        persona=spec.persona,
        ctx=spec.max_seq_len,
    )
    path = os.path.join(out_dir, "Modelfile")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


def publish(spec: SpecializationSpec, modelfile_path: str) -> bool:
    """Run `ollama create <output_tag> -f Modelfile` if ollama is installed.

    Returns True if published, False if the ollama CLI isn't available (the
    Modelfile is still written for a later manual `ollama create`).
    """
    if shutil.which("ollama") is None:
        return False
    subprocess.run(
        ["ollama", "create", spec.output_tag, "-f", modelfile_path],
        check=True,
    )
    return True
