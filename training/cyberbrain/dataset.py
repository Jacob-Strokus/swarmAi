"""Generate a task dataset for one cyber specialization.

Mirrors the three-part NetSecData recipe from the Hackphyr paper, which its
ablation shows is the part that actually moves the win rate:

  I.   Environment understanding — Q&A about sampled states and the rules.
  II.  Valid actions            — is this action well-formed JSON and valid here?
  III. Good actions             — in this state, what is a useful next action?

A *teacher* (a frontier model) answers parts I and II; part III ideally comes
from rollouts recorded in the range (swarm-lab). This module is self-contained:
it samples synthetic states so data generation never imports the range, and it
accepts an optional trajectory file for faithful "good action" examples.

Output is a chat-format JSONL ready for TRL's SFT trainer. Runs offline with the
mock teacher so the pipeline is exercisable with no API keys.
"""
from __future__ import annotations

import json
import random
from typing import Callable, Iterable

from .specs import SpecializationSpec

# A Teacher turns (system, user) into a completion string. Bring your own
# frontier model; `mock_teacher` is for dry runs and tests.
Teacher = Callable[[str, str], str]

_HOSTS = ["192.168.1.10", "192.168.1.20", "10.0.0.5", "10.0.0.6"]
_SERVICES = ["ssh", "http", "smb", "postgres"]
_DATA = ["db_dump", "credentials", "customer_pii"]


def sample_states(n: int, seed: int = 0) -> list[dict]:
    """Synthesize `n` plausible environment states to ask questions about."""
    rng = random.Random(seed)
    states = []
    for _ in range(n):
        known_hosts = rng.sample(_HOSTS, rng.randint(1, len(_HOSTS)))
        controlled = rng.sample(known_hosts, rng.randint(0, len(known_hosts)))
        states.append(
            {
                "known_networks": ["192.168.1.0/24", "10.0.0.0/24"],
                "known_hosts": known_hosts,
                "controlled_hosts": ["attacker", *controlled],
                "known_services": {
                    h: rng.sample(_SERVICES, rng.randint(0, 2)) for h in known_hosts
                },
                "known_data": {},
            }
        )
    return states


def _chat(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def gen_understanding(spec: SpecializationSpec, teacher: Teacher, states: list[dict]) -> Iterable[dict]:
    """Part I: questions about what the state contains and what the rules are."""
    system = spec.persona
    made = 0
    for state in states:
        for _ in range(spec.questions_per_state):
            if made >= spec.n_understanding:
                return
            state_text = json.dumps(state)
            user = (
                "Given this environment state, ask yourself one concrete question "
                "about what is known or what is possible, and answer it.\n"
                f"State: {state_text}"
            )
            yield _chat(system, f"State: {state_text}\nWhat do you know here?", teacher(system, user))
            made += 1


def gen_valid_actions(spec: SpecializationSpec, teacher: Teacher, states: list[dict]) -> Iterable[dict]:
    """Part II: teach well-formed, schema-valid JSON actions for this state."""
    system = spec.persona
    actions = list(spec.actions.items())
    rng = random.Random(1)
    for i in range(spec.n_valid):
        state = rng.choice(states)
        name, params = rng.choice(actions)
        example = {p: rng.choice(state.get("known_hosts", ["unknown"])) for p in params}
        answer = json.dumps({"action": name, "params": example})
        user = (
            f"In this state, produce one well-formed {name} action as JSON.\n"
            f"Required params: {params}\nState: {json.dumps(state)}"
        )
        # Teacher may refine, but the schema-correct answer is the label.
        yield _chat(system, user, answer)


def gen_good_actions(
    spec: SpecializationSpec,
    states: list[dict],
    trajectories: list[dict] | None = None,
) -> Iterable[dict]:
    """Part III: state -> a useful, state-changing next action.

    Faithful examples come from rollouts in the range (pass `trajectories`
    exported from swarm-lab). Without them, synthesize reasonable progressions so
    the pipeline still runs; swap in real rollouts for a production brain.
    """
    system = spec.persona
    if trajectories:
        for t in trajectories[: spec.n_good]:
            yield _chat(system, json.dumps(t["state"]), json.dumps(t["action"]))
        return

    # Synthetic fallback: pick the first action whose params we can fill and that
    # plausibly advances knowledge from this state.
    rng = random.Random(2)
    names = list(spec.actions)
    for i in range(spec.n_good):
        state = rng.choice(states)
        name = names[i % len(names)]
        params = spec.actions[name]
        filled = {p: (state.get("known_hosts", ["192.168.1.10"])[0]) for p in params}
        user = f"What is the best next action here?\nState: {json.dumps(state)}"
        yield _chat(system, user, json.dumps({"action": name, "params": filled}))


def build_dataset(
    spec: SpecializationSpec,
    teacher: Teacher,
    *,
    trajectories: list[dict] | None = None,
    seed: int = 0,
) -> list[dict]:
    """Assemble all three parts into one chat-format dataset."""
    states = sample_states(spec.n_states, seed=seed)
    rows: list[dict] = []
    rows += list(gen_understanding(spec, teacher, states))
    rows += list(gen_valid_actions(spec, teacher, states))
    rows += list(gen_good_actions(spec, states, trajectories))
    return rows


def write_jsonl(rows: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# --- teachers ----------------------------------------------------------

def mock_teacher(system: str, user: str) -> str:
    """Deterministic offline teacher for dry runs and tests."""
    return "This state exposes known hosts and services; the next step is to enumerate services on an uncontrolled host."


def openai_compatible_teacher(base_url: str, api_key: str, model: str) -> Teacher:
    """A teacher backed by any OpenAI-compatible chat endpoint (bring your own
    frontier model). httpx is imported lazily."""
    import httpx

    def _call(system: str, user: str) -> str:
        r = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.7,
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    return _call
