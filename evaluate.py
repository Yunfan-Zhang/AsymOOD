from __future__ import annotations

import argparse
import json
from pathlib import Path

from asymood.config import read_yaml
from asymood.distributed import initialize, shutdown
from asymood.evaluation import run_evaluation
from asymood.manifest import read_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a completed AsymOOD run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    read_manifest(run_dir)
    config = read_yaml(run_dir / "config.yaml")
    if args.data_root is not None:
        config["data_root"] = args.data_root
    if args.device is not None:
        config["device"] = args.device
    if args.workers is not None:
        config["workers"] = args.workers
    context = initialize(config.get("device", "cuda"))
    try:
        results = run_evaluation(config, run_dir, context)
        if context.is_main:
            print(json.dumps(results, indent=2, sort_keys=True, allow_nan=True))
    finally:
        shutdown()


if __name__ == "__main__":
    main()
