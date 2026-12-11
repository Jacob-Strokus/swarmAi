"""The cyber action vocabulary — a specialist agent's output contract.

A specialized agent does not *execute* anything. It emits **intent**: a typed
action, as validated JSON, that some external executor (the swarm-lab range)
carries out. This module owns that language — the action shape, the per-
specialization schema, and robust parsing — so every agent gets the same
guarantees and nothing downstream has to re-implement JSON handling.

Keeping parsing here is deliberate: the Hackphyr paper found that invalid-action
cascades are a dominant failure mode (worst in the un-fine-tuned base model), so
extraction + validation + a single repair prompt is a first-class concern, not an
afterthought.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

# An ActionSchema maps an action name to the parameter keys it requires. Each
# specialization (see swarm.brains) carries its own schema, so minting a new
# cyber specialist can define a new action vocabulary without touching core.
ActionSchema = Mapping[str, Sequence[str]]


class InvalidAction(ValueError):
    """Raised when text can't be parsed into a schema-valid Action."""


@dataclass(frozen=True)
class Action:
    """One high-level action an agent wants performed. `type` is the action
    name; `params` are its string arguments. Abstract by design — it describes
    intent, not a payload or a packet."""

    type: str
    params: Mapping[str, str]

    def to_json(self) -> str:
        return json.dumps({"action": self.type, "params": dict(self.params)})


# The canonical operator vocabulary from the Hackphyr / NetSecGame work. Other
# specializations declare their own; this is just the best-studied one.
OPERATOR_ACTIONS: ActionSchema = {
    "ScanNetwork": ("target_network",),
    "FindServices": ("target_host",),
    "FindData": ("target_host",),
    "ExploitService": ("target_host", "target_service"),
    "ExfiltrateData": ("source_host", "target_host", "data"),
}

_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model completion. Models wrap JSON in
    prose or code fences; we take the outermost {...} and parse it."""
    match = _JSON_OBJ.search(text)
    if not match:
        raise InvalidAction("no JSON object found in output")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise InvalidAction(f"malformed JSON: {exc.msg}") from exc
    if not isinstance(obj, dict):
        raise InvalidAction("JSON payload is not an object")
    return obj


def parse_action(text: str, schema: ActionSchema) -> Action:
    """Parse and validate a model completion into an Action for `schema`.

    Accepts either {"action": "...", "params": {...}} or a flattened
    {"action": "...", "<param>": "..."} shape. Raises InvalidAction on anything
    that isn't a known action with all required parameters present.
    """
    obj = _extract_json_object(text)
    name = obj.get("action") or obj.get("type")
    if not name:
        raise InvalidAction("missing 'action' field")
    if name not in schema:
        raise InvalidAction(f"unknown action '{name}'; valid: {sorted(schema)}")

    params = obj.get("params")
    if not isinstance(params, dict):
        # flattened form: required params sit at the top level alongside "action"
        params = {k: obj[k] for k in schema[name] if k in obj}

    missing = [p for p in schema[name] if p not in params]
    if missing:
        raise InvalidAction(f"action '{name}' missing params: {missing}")

    # Keep only schema params, coerce to str, drop extras.
    clean = {p: str(params[p]) for p in schema[name]}
    return Action(type=name, params=clean)


def try_parse_action(text: str, schema: ActionSchema) -> Action | None:
    """Non-raising variant: returns None instead of raising InvalidAction."""
    try:
        return parse_action(text, schema)
    except InvalidAction:
        return None


def describe_schema(schema: ActionSchema) -> str:
    """Render a schema as prompt-ready lines, one action per line."""
    return "\n".join(
        f"- {name}({', '.join(params)})" for name, params in schema.items()
    )


def schema_examples(schema: ActionSchema) -> str:
    """One in-context JSON example per action type (the paper's prompt pattern)."""
    lines = []
    for name, params in schema.items():
        example = {p: f"<{p}>" for p in params}
        lines.append(json.dumps({"action": name, "params": example}))
    return "\n".join(lines)
