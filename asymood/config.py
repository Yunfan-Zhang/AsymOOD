from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_METHODS = ("pascl", "cocl")
SUPPORTED_DATASETS = ("cifar10", "cifar100", "imagenet")
SUPPORTED_COMPONENTS = ("all", "ehno", "edft", "none")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def read_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"configuration file not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration must be a mapping: {source}")
    return data


def preset_path(base_method: str, dataset: str) -> Path:
    if base_method not in SUPPORTED_METHODS or dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"unsupported method/dataset pair: {base_method}/{dataset}")
    return PROJECT_ROOT / "configs" / f"{base_method}_{dataset}.yaml"


def resolve_config(
    base_method: str,
    dataset: str,
    user_config: str | Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = read_yaml(preset_path(base_method, dataset))
    if user_config is not None:
        config = deep_merge(config, read_yaml(user_config))

    overrides = {key: value for key, value in (cli_overrides or {}).items() if value is not None}
    asymood_overrides = {}
    if "ehno_radius" in overrides:
        asymood_overrides["ehno_radius"] = overrides.pop("ehno_radius")
    if "edft_radius" in overrides:
        asymood_overrides["edft_radius"] = overrides.pop("edft_radius")
    if asymood_overrides:
        config["asymood"] = deep_merge(config.get("asymood", {}), asymood_overrides)
    config.update(overrides)

    config["base_method"] = base_method
    config["dataset"] = dataset
    config.setdefault("components", "all")
    config.setdefault("output_root", str(PROJECT_ROOT / "runs"))
    config.setdefault("device", "cuda")
    config.setdefault("seed", 25)
    config.setdefault("workers", 4)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config.get("components") not in SUPPORTED_COMPONENTS:
        raise ValueError(f"unsupported component selection: {config.get('components')}")
    if not config.get("data_root"):
        raise ValueError("data_root must be provided by --data-root or the YAML configuration")
    if int(config.get("workers", 0)) < 0:
        raise ValueError("workers must be non-negative")
    if int(config.get("auxiliary_samples", 0)) <= 0:
        raise ValueError("auxiliary_samples must be positive")
    for name in ("ehno_radius", "edft_radius"):
        value = float(config["asymood"][name])
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if float(config["asymood"].get("ehno_temperature", 1.0)) <= 0:
        raise ValueError("ehno_temperature must be positive")
    steps = config["asymood"].get("edft_steps", 10)
    if isinstance(steps, bool) or int(steps) != steps or int(steps) < 0:
        raise ValueError("edft_steps must be a non-negative integer")
    if float(config["asymood"].get("edft_step_size", 0.01)) < 0:
        raise ValueError("edft_step_size must be non-negative")
    if config["dataset"] in {"cifar10", "cifar100"}:
        ratio = float(config["data"]["imbalance_ratio"])
        if not 0 < ratio <= 1:
            raise ValueError("data.imbalance_ratio must lie in (0, 1]")
    sections = ("training", "stage2") if config["base_method"] == "pascl" else ("training",)
    for section in sections:
        if int(config[section]["epochs"]) <= 0:
            raise ValueError(f"{section}.epochs must be positive")
        if float(config[section]["learning_rate"]) <= 0:
            raise ValueError(f"{section}.learning_rate must be positive")
        if config[section].get("scheduler", "cosine") == "multistep":
            milestones = [int(value) for value in config[section].get("milestones", [])]
            if not milestones or milestones != sorted(set(milestones)) or milestones[0] < 0:
                raise ValueError(f"{section}.milestones must be non-negative and strictly increasing")
    for name in ("train_batch_size", "ood_batch_size", "eval_batch_size"):
        if int(config["data"][name]) <= 0:
            raise ValueError(f"data.{name} must be positive")
    if config["base_method"] == "pascl" and int(config["stage2"]["batch_size"]) <= 0:
        raise ValueError("stage2.batch_size must be positive")


def save_config(config: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)


def comparable_config(config: dict[str, Any]) -> dict[str, Any]:
    ignored = {"data_root", "device", "workers", "resume", "output_root", "run_name"}
    return {key: value for key, value in config.items() if key not in ignored}
