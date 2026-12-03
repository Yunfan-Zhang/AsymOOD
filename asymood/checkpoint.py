from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import comparable_config


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # map_location may move saved RNG ByteTensors to a CUDA device.
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    stage: str,
    rng_state: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "stage": stage,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "config": config,
        "rng": capture_rng_state() if rng_state is None else rng_state,
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def _normalize_state_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if state and all(key.startswith("module.") for key in state):
        return {key.removeprefix("module."): value for key, value in state.items()}
    return state


def load_model_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    target = unwrap_model(model)
    normalized = _normalize_state_keys(state)
    target.load_state_dict(normalized, strict=True)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    expected_config: dict[str, Any] | None = None,
    restore_rng: bool = False,
    rng_rank: int = 0,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a trusted training checkpoint, including optimizer and RNG state.

    These checkpoints use pickle (weights_only=False). Do not load files
    from an untrusted source.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint not found: {source}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    required = {"model", "epoch", "best_metric", "config", "stage"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"invalid checkpoint; missing keys: {sorted(missing)}")
    if expected_config is not None and comparable_config(payload["config"]) != comparable_config(expected_config):
        raise ValueError("checkpoint configuration does not match the resolved run configuration")

    load_model_state(model, payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng and payload.get("rng") is not None:
        rng = payload["rng"]
        if isinstance(rng, list):
            if not 0 <= rng_rank < len(rng):
                raise ValueError(f"checkpoint has no RNG state for rank {rng_rank}")
            rng = rng[rng_rank]
        restore_rng_state(rng)
    return payload
