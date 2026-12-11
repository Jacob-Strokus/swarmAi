# cyberbrain — minting specialized cyber brains

The pipeline that produces the local fine-tuned models the swarmAI runtime
assembles into a swarm. **One spec in, one specialized brain out.** Run it once
per specialization to grow the stable.

```
spec.yaml ─► dataset (3-part, à la NetSecData) ─► QLoRA fine-tune ─► Ollama tag
             teacher answers I & II;              Zephyr-7B base,     swarmai/<name>:7b
             part III from range rollouts         r=4 α=32, 2 epochs  (imported by runtime)
```

## The pipeline (Hackphyr recipe)

1. **Dataset** — three parts, following the paper's ablation (part III is what
   moves the win rate):
   - *Environment understanding* — Q&A about sampled states and rules.
   - *Valid actions* — well-formed, schema-valid JSON actions.
   - *Good actions* — state → useful next action. Best sourced from rollouts
     recorded in the range (swarm-lab); synthesized as a fallback so the pipeline
     always runs.
   A *teacher* (any OpenAI-compatible frontier model) answers parts I and II.
2. **Fine-tune** — QLoRA on a 4-bit base: `r`/`alpha` from the spec, cosine
   schedule, 2 epochs, lr 2e-4, seq-len 2048 — single-GPU, per the paper.
3. **Serve** — write an Ollama `Modelfile` that bakes in the specialization's
   persona and publish it under `output_tag`. That tag is the handshake to the
   runtime's `swarm/brains/roster.py`.

## Install & run

```bash
pip install -e .                 # pure-python parts (specs, dataset, serve-file)
pip install -e ".[train]"        # + GPU training stack (torch/transformers/peft/trl/bnb)

# offline smoke test — builds the dataset with a mock teacher, no GPU, no keys
cyberbrain mint --spec specs/recon.yaml --dry-run

# full run with a real teacher + GPU
TEACHER_API_KEY=... cyberbrain mint --spec specs/operator.yaml \
    --teacher-base-url https://api.openai.com/v1 --teacher-model gpt-4o
```

## The handshake with the runtime

Each spec's `output_tag` **must** equal the `model_tag` of the matching
`Specialization` in `swarm/brains/roster.py`. Train writes the tag; runtime reads
it. Nothing else couples the two repos — the environment and the frontier teacher
both stay out of the runtime.

## Adding a specialist

1. Copy a `specs/*.yaml`, set `name`, `persona`, `actions`, and a unique
   `output_tag`.
2. `cyberbrain mint --spec specs/<new>.yaml`.
3. Add a matching `Specialization(...)` to `swarm/brains/roster.py` with the same
   `model_tag` and action schema.
4. `swarm assemble <new> ...` — it's now a brain the swarm can field.
