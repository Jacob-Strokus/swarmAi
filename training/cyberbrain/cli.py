"""cyberbrain — mint a specialized cyber brain from a spec.

    cyberbrain mint --spec specs/recon.yaml                 # full pipeline
    cyberbrain mint --spec specs/recon.yaml --dry-run       # offline: data only, mock teacher
    cyberbrain mint --spec specs/recon.yaml --steps dataset # just build the dataset

One spec -> one brain. Repeat across specs to grow the stable of specialists the
swarm assembles from.
"""
from __future__ import annotations

import argparse
import os

from .dataset import build_dataset, mock_teacher, openai_compatible_teacher, write_jsonl
from .specs import SpecializationSpec


def _teacher(args):
    if args.dry_run or args.teacher_base_url is None:
        return mock_teacher
    return openai_compatible_teacher(
        args.teacher_base_url,
        os.environ.get("TEACHER_API_KEY", ""),
        args.teacher_model,
    )


def _mint(args) -> None:
    spec = SpecializationSpec.from_yaml(args.spec)
    steps = args.steps.split(",") if args.steps else ["dataset", "finetune", "serve"]
    os.makedirs(args.out, exist_ok=True)
    dataset_path = os.path.join(args.out, f"{spec.name}.jsonl")

    if "dataset" in steps:
        rows = build_dataset(spec, _teacher(args))
        write_jsonl(rows, dataset_path)
        print(f"[dataset] {len(rows)} rows -> {dataset_path}")

    if args.dry_run:
        print("[dry-run] skipping finetune/serve (no GPU work)")
        return

    adapter_dir = None
    if "finetune" in steps:
        from .finetune import finetune  # heavy imports only when actually training

        adapter_dir = finetune(spec, dataset_path, args.out)
        print(f"[finetune] adapter -> {adapter_dir}")

    if "serve" in steps:
        from .serve import publish, write_modelfile

        weights = args.weights or adapter_dir or spec.base_model
        modelfile = write_modelfile(spec, weights, args.out)
        published = publish(spec, modelfile)
        where = spec.output_tag if published else f"{modelfile} (run `ollama create` manually)"
        print(f"[serve] {where}")


def main() -> None:
    p = argparse.ArgumentParser(prog="cyberbrain", description="mint specialized cyber brains")
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mint", help="run the dataset -> finetune -> serve pipeline")
    m.add_argument("--spec", required=True, help="path to a specialization YAML")
    m.add_argument("--out", default="./artifacts", help="output directory")
    m.add_argument("--steps", default="", help="comma list: dataset,finetune,serve")
    m.add_argument("--dry-run", action="store_true", help="offline: dataset only, mock teacher")
    m.add_argument("--weights", default="", help="GGUF/merged weights for the serve step")
    m.add_argument("--teacher-base-url", default=None, help="OpenAI-compatible teacher endpoint")
    m.add_argument("--teacher-model", default="gpt-4o", help="teacher model name")

    args = p.parse_args()
    if args.command == "mint":
        _mint(args)


if __name__ == "__main__":
    main()
