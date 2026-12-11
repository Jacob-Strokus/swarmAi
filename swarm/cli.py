"""swarmAI command-line entrypoint.

    swarm brains                       # list available specialized brains
    swarm assemble recon operator      # build a swarm and run one offline turn

The CLI is for inspection and a keyless smoke test. Driving a swarm against a
real range is done programmatically by the harness (swarm-lab), not here.
"""
from __future__ import annotations

import argparse
import asyncio

from .assembly import assemble, frontier_backend, local_backend, mock_backend
from .brains import default_registry
from .core.mission import Mission


def _cmd_brains(args) -> None:
    reg = default_registry()
    for spec in reg.all():
        actions = ", ".join(spec.actions)
        print(f"{spec.name:10s} {spec.model_tag:22s} [{actions}]")
        print(f"           {spec.description}")


async def _cmd_assemble(args) -> None:
    if args.frontier:
        backend, label = frontier_backend(args.frontier, args.model or None), args.frontier
    elif args.local:
        backend, label = local_backend(), "local"
    else:
        backend, label = mock_backend(), "mock"
    swarm = assemble(args.specializations, backend=backend)
    mission = Mission(objective=args.objective or "demonstrate one coordinated turn")
    # A single observation to show the swarm emits actions. A real run is driven
    # step by step by the harness; this is just a smoke test.
    swarm.observe({"known_networks": "192.168.1.0/24", "controlled_hosts": "attacker"})
    actions = await swarm.decide(mission)
    print(f"[swarm: {', '.join(swarm.roster)}]  backend={label}\n")
    for name, action in actions.items():
        print(f"{name:10s} -> {action.to_json()}")
    if not actions:
        print("(no valid actions this turn)")


def main() -> None:
    p = argparse.ArgumentParser(prog="swarm", description="swarmAI swarm runner")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("brains", help="list available specialized brains")

    a = sub.add_parser("assemble", help="assemble a swarm and run one offline turn")
    a.add_argument("specializations", nargs="+", help="e.g. recon operator triage")
    a.add_argument("--objective", default="", help="mission objective")
    a.add_argument("--local", action="store_true", help="serve real brains via Ollama")
    a.add_argument("--frontier", choices=["anthropic", "openai"], help="use a frontier lab model instead")
    a.add_argument("--model", default="", help="override the frontier model name")

    args = p.parse_args()
    if args.command == "brains":
        _cmd_brains(args)
    elif args.command == "assemble":
        asyncio.run(_cmd_assemble(args))


if __name__ == "__main__":
    main()
