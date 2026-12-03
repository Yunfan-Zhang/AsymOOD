from __future__ import annotations

import argparse
from pathlib import Path

import torch.distributed as dist

from asymood.config import (
    SUPPORTED_COMPONENTS,
    SUPPORTED_DATASETS,
    SUPPORTED_METHODS,
    read_yaml,
    resolve_config,
)
from asymood.distributed import initialize, seed_everything, shutdown
from asymood.manifest import resolve_run_dir
from asymood.runner import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train AsymOOD with a supported base method.")
    parser.add_argument("--base-method", choices=SUPPORTED_METHODS)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root")
    parser.add_argument("--output-root")
    parser.add_argument("--run-name")
    parser.add_argument("--components", choices=SUPPORTED_COMPONENTS)
    parser.add_argument("--config")
    parser.add_argument("--resume", metavar="RUN_DIR")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--ehno-radius", type=float)
    parser.add_argument("--edft-radius", type=float)
    return parser


def _resume_defaults(path: str | None) -> dict:
    if path is None:
        return {}
    return read_yaml(Path(path).expanduser().resolve() / "config.yaml")


def main() -> None:
    args = build_parser().parse_args()
    saved = _resume_defaults(args.resume)
    base_method = args.base_method or saved.get("base_method")
    dataset = args.dataset or saved.get("dataset")
    if base_method is None or dataset is None:
        raise SystemExit("--base-method and --dataset are required for a new run")
    if saved and (saved["base_method"] != base_method or saved["dataset"] != dataset):
        raise ValueError("resume method/dataset does not match the command line")

    user_config = args.config or (str(Path(args.resume) / "config.yaml") if args.resume else None)
    overrides = {
        "data_root": args.data_root,
        "output_root": args.output_root,
        "run_name": args.run_name,
        "components": args.components,
        "device": args.device,
        "seed": args.seed,
        "workers": args.workers,
        "ehno_radius": args.ehno_radius,
        "edft_radius": args.edft_radius,
    }
    config = resolve_config(base_method, dataset, user_config, overrides)
    context = initialize(config["device"])
    try:
        run_dir = resolve_run_dir(config, args.resume)
        if context.distributed:
            # Automatic timestamps can differ when ranks start across a second.
            shared_directory = [str(run_dir) if context.is_main else None]
            dist.broadcast_object_list(shared_directory, src=0)
            run_dir = Path(shared_directory[0])
        seed_everything(config["seed"], context.rank)
        if context.is_main:
            print(f"Run directory: {run_dir}")
        run_training(config, run_dir, context, resume=args.resume is not None)
    finally:
        shutdown()


if __name__ == "__main__":
    main()
