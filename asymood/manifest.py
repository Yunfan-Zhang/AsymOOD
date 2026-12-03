from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MANIFEST_NAME = "manifest.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    if not cleaned:
        raise ValueError("run name must contain at least one letter or digit")
    return cleaned[:80]


def resolve_run_dir(config: dict[str, Any], resume: str | None = None) -> Path:
    if resume:
        run_dir = Path(resume).expanduser().resolve()
        if not (run_dir / MANIFEST_NAME).is_file():
            raise FileNotFoundError(f"resume directory has no manifest: {run_dir}")
        return run_dir
    name = config.get("run_name") or datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(config["output_root"]).expanduser().resolve() / config["base_method"] / config["dataset"] / _safe_name(name)


def initialize_manifest(run_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    stages = ["stage1", "stage2"] if config["base_method"] == "pascl" else ["main"]
    manifest = {
        "format_version": 1,
        "method": config["base_method"],
        "dataset": config["dataset"],
        "created_at": _timestamp(),
        "updated_at": _timestamp(),
        "config": "config.yaml",
        "stages": {
            stage: {
                "status": "pending",
                "latest_checkpoint": None,
                "best_checkpoint": None,
                "best_metric": None,
            }
            for stage in stages
        },
    }
    write_manifest(run_dir, manifest)
    return manifest


def read_manifest(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_manifest(run_dir: str | Path, manifest: dict[str, Any]) -> None:
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = _timestamp()
    path = directory / MANIFEST_NAME
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def update_stage(
    run_dir: str | Path,
    stage: str,
    status: str,
    latest_checkpoint: str | None = None,
    best_checkpoint: str | None = None,
    best_metric: float | None = None,
) -> dict[str, Any]:
    manifest = read_manifest(run_dir)
    if stage not in manifest["stages"]:
        raise ValueError(f"unknown stage: {stage}")
    entry = manifest["stages"][stage]
    entry["status"] = status
    if latest_checkpoint is not None:
        entry["latest_checkpoint"] = latest_checkpoint
    if best_checkpoint is not None:
        entry["best_checkpoint"] = best_checkpoint
    if best_metric is not None:
        entry["best_metric"] = float(best_metric)
    write_manifest(run_dir, manifest)
    return manifest


def checkpoint_for_evaluation(run_dir: str | Path, stage: str) -> Path:
    directory = Path(run_dir).resolve()
    manifest = read_manifest(directory)
    entry = manifest["stages"].get(stage)
    if entry is None:
        raise ValueError(f"stage is not present in manifest: {stage}")
    relative = entry.get("latest_checkpoint") or entry.get("best_checkpoint")
    if not relative:
        raise ValueError(f"stage has no checkpoint: {stage}")
    checkpoint = (directory / relative).resolve()
    if directory not in checkpoint.parents:
        raise ValueError("checkpoint path escapes the run directory")
    return checkpoint
