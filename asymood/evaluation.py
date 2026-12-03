from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from .checkpoint import load_checkpoint
from .data import DataBundle, build_evaluation_data
from .distributed import DistributedContext, barrier
from .manifest import checkpoint_for_evaluation
from .metrics import grouped_accuracy, ood_metrics, split_sc_ood_scores
from .models import build_cocl_model, build_pascl_model
from .partitions import build_class_partition


def _model(config: dict[str, Any], context: DistributedContext) -> nn.Module:
    result = build_pascl_model(config) if config["base_method"] == "pascl" else build_cocl_model(config)
    result.to(context.device)
    result.eval()
    return result


def _gather(values: list) -> list:
    if not (dist.is_available() and dist.is_initialized()):
        return values
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, values)
    return [item for rank_values in gathered for item in rank_values]


@torch.no_grad()
def _id_predictions(model: nn.Module, loader, config: dict[str, Any], device: torch.device):
    predictions: list[int] = []
    targets: list[int] = []
    scores: list[float] = []
    num_classes = int(config["num_classes"])
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        id_logits = logits[:, :num_classes]
        predictions.extend(id_logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())
        if config["base_method"] == "cocl":
            scores.extend(logits.softmax(dim=1)[:, num_classes].cpu().tolist())
        else:
            scores.extend((-id_logits.softmax(dim=1).max(dim=1).values).cpu().tolist())
    return _gather(predictions), _gather(targets), _gather(scores)


@torch.no_grad()
def _ood_scores(model: nn.Module, loader, config: dict[str, Any], device: torch.device):
    scores: list[float] = []
    semantic_labels: list[int] = []
    num_classes = int(config["num_classes"])
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if config["base_method"] == "cocl":
            batch_scores = logits.softmax(dim=1)[:, num_classes]
        else:
            batch_scores = -logits[:, :num_classes].softmax(dim=1).max(dim=1).values
        scores.extend(batch_scores.cpu().tolist())
        semantic_labels.extend(labels.tolist())
    return _gather(scores), _gather(semantic_labels)


def run_evaluation(config: dict[str, Any], run_dir: Path, context: DistributedContext) -> dict[str, Any]:
    bundle: DataBundle = build_evaluation_data(config, context)
    partition = build_class_partition(config["dataset"], config["class_counts"])

    if config["base_method"] == "pascl":
        id_model = _model(config, context)
        load_checkpoint(checkpoint_for_evaluation(run_dir, "stage2"), id_model, expected_config=config, map_location=context.device)
        predictions, targets, _ = _id_predictions(id_model, bundle.validation, config, context.device)
        ood_model = _model(config, context)
        load_checkpoint(checkpoint_for_evaluation(run_dir, "stage1"), ood_model, expected_config=config, map_location=context.device)
        _, _, id_scores = _id_predictions(ood_model, bundle.validation, config, context.device)
    else:
        ood_model = _model(config, context)
        load_checkpoint(checkpoint_for_evaluation(run_dir, "main"), ood_model, expected_config=config, map_location=context.device)
        predictions, targets, id_scores = _id_predictions(ood_model, bundle.validation, config, context.device)

    results: dict[str, Any] = {"accuracy": grouped_accuracy(predictions, targets, partition), "ood": {}}
    if not bundle.ood:
        raise FileNotFoundError("no OOD evaluation metadata was found under the configured data root")
    for name, loader in bundle.ood.items():
        scores, semantic_labels = _ood_scores(ood_model, loader, config, context.device)
        real_id, real_ood = split_sc_ood_scores(id_scores, scores, semantic_labels)
        results["ood"][name] = ood_metrics(real_id, real_ood)
    results["ood_mean"] = {
        metric: sum(values[metric] for values in results["ood"].values()) / len(results["ood"])
        for metric in next(iter(results["ood"].values()))
    }

    if context.is_main:
        with (run_dir / "evaluation.json").open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, sort_keys=True, allow_nan=True)
            handle.write("\n")
    barrier()
    return results
