# swarmAI

Build **realistic, cyber-specialized AI agents** from local fine-tuned "brains"
and **form them into swarms**. A specialist is a small local model fine-tuned for
one cyber task (recon, operator, triage, …) wrapped in an agent that reasons over
what it knows and emits one validated action per turn. Assemble several into a
swarm and hand the swarm to a range to drive.

swarmAI builds and coordinates the agents. It does **not** own the environment.
The range you deploy the swarm into — the one that executes actions, scores them,
and attributes behavior — lives in the separate **swarm-lab** repo. swarmAI emits
*intent*; swarm-lab executes it.

```
specialized brains        agents                      the swarm
(local fine-tunes)   ─►   persona + ReAct + memory ─►  cooperate over a shared
recon / operator /        emit ONE validated          blackboard, driven step by
triage / …                JSON action per turn         step by an external range
```

## The two halves, and the seam

| | lives in | does |
|---|---|---|
| specialized brains + agents + swarm | **swarmAI** (this repo) | decide what to do |
| the range: execute, score, instrument, attribute | **swarm-lab** | measure what they did |

The only coupling is small and explicit: each specialization names a `model_tag`
(the local brain that powers it), and the swarm exposes `observe()` / `decide()`
so the range owns the loop. swarmAI never imports the range.

## Install

```bash
pip install -e ".[dev]"          # core + tests, no model serving, no network
pytest                           # all green, fully offline (mock brains)

pip install -e ".[local]"        # add httpx to serve real brains via Ollama
```

## Use

```bash
swarm brains                     # list available specialized brains
swarm assemble recon operator    # build a swarm, run one offline turn (mock brains)
swarm assemble recon operator --local              # serve the real local brains via Ollama
swarm assemble recon operator --frontier anthropic # or power the swarm with a frontier model
```

```python
import asyncio
from swarm import assemble, local_backend
from swarm.core.mission import Mission

swarm = assemble(["recon", "operator"], backend=local_backend())  # real local brains
mission = Mission(objective="map and assess the target subnet")

# The range (swarm-lab) owns this loop:
swarm.observe(observation)                 # observation comes from the range
actions = asyncio.run(swarm.decide(mission))   # {agent_name: Action}  — intent for the range
```

See `examples/assemble_swarm.py` for the full drive loop against a throwaway toy
range.

### Backends

A *backend* decides which brain powers each specialist. Local fine-tunes are the
default; the others are there when you want them:

```python
from swarm import assemble, local_backend, frontier_backend, mixed_backend

assemble(["recon", "operator"])                                   # mock (offline)
assemble(["recon", "operator"], backend=local_backend())          # local fine-tuned brains
assemble(["recon", "operator"], backend=frontier_backend("anthropic"))  # whole swarm on a frontier model
assemble(                                                          # mix: local by default,
    ["recon", "operator"],                                        # frontier for the hard specialist
    backend=mixed_backend(local_backend(), {"operator": frontier_backend("anthropic")}),
)
```

Frontier brains aren't fine-tuned on the task — they get the specialization's
persona and action vocabulary through the prompt. Needs `pip install
".[frontier]"` and an API key (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`).

## Minting brains

The stable of specialized brains is produced by the separate **training package**
(`training/`), not at runtime. It generates a task dataset, QLoRA-fine-tunes a
small base model, and publishes the result as a local Ollama tag that a
specialization references. One pipeline, many specialists.

```bash
cd training
pip install -e ".[train]"
cyberbrain mint --spec specs/recon.yaml          # dataset -> QLoRA -> Ollama tag
```

See [`training/README.md`](training/README.md). Runtime (`swarm/`) stays
dependency-free; the heavy ML stack is confined to the training package.

## Layout

- `swarm/core/` — `Agent`, `Swarm`, `Blackboard`, `Mission`, and the `actions`
  vocabulary (typed actions + JSON parse/validate/repair).
- `swarm/brains/` — `Specialization` + `BrainRegistry` + the default roster: the
  runtime stable of specialized brains.
- `swarm/providers/` — `local` (brains via Ollama) and `mock` (offline) behind one
  interface.
- `swarm/assembly.py` — `assemble(names, backend=…)` ties it together.
- `training/` — the minting pipeline (separate package).

## Responsible use

Agents emit abstract actions; they execute nothing on their own. Any gating of
real execution belongs to whatever drives them (the range). The specialists are
decision-makers studied inside an authorized, instrumented range — see
[`SECURITY.md`](SECURITY.md).

## License

MIT © 2026 Jacob Strokus
