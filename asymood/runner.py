from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import capture_rng_state, load_checkpoint, save_checkpoint, unwrap_model
from .config import comparable_config, read_yaml, save_config
from .data import DataBundle, build_training_data
from .distributed import DistributedContext, barrier
from .manifest import initialize_manifest, read_manifest, update_stage
from .models import build_cocl_model, build_pascl_model
from .partitions import build_class_partition
from .trainers import cocl_loss, configure_stage2_trainable, pascl_stage1_loss, pascl_stage2_loss


def _new_model(config: dict[str, Any]) -> nn.Module:
    return build_pascl_model(config) if config["base_method"] == "pascl" else build_cocl_model(config)


def _build_model(config: dict[str, Any], context: DistributedContext) -> nn.Module:
    model = _new_model(config)
    model.to(context.device)
    if context.distributed:
        device_ids = [context.local_rank] if context.device.type == "cuda" else None
        model = DistributedDataParallel(model, device_ids=device_ids)
    return model


def _build_stage2_model(
    config: dict[str, Any],
    checkpoint: Path,
    context: DistributedContext,
) -> nn.Module:
    base_model = _new_model(config).to(context.device)
    load_checkpoint(checkpoint, base_model, expected_config=config, map_location=context.device)
    configure_stage2_trainable(base_model)
    if context.distributed:
        device_ids = [context.local_rank] if context.device.type == "cuda" else None
        return DistributedDataParallel(base_model, device_ids=device_ids)
    return base_model


def _gather_rng_states(context: DistributedContext):
    local_state = capture_rng_state()
    if not context.distributed:
        return local_state
    states = [None for _ in range(context.world_size)]
    dist.all_gather_object(states, local_state)
    return states


def _optimizer(parameters, settings: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(settings.get("optimizer", "adam")).lower()
    learning_rate = float(settings["learning_rate"])
    weight_decay = float(settings.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=float(settings.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(settings.get("nesterov", False)),
        )
    raise ValueError(f"unsupported optimizer: {name}")


def _scheduler(optimizer: torch.optim.Optimizer, settings: dict[str, Any]):
    name = str(settings.get("scheduler", "cosine")).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(settings["epochs"])))
    if name == "multistep":
        milestones = [int(value) for value in settings.get("milestones", [])]
        if not milestones:
            raise ValueError("multistep scheduler requires milestones")
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    if name == "none":
        return None
    raise ValueError(f"unsupported scheduler: {name}")


def _to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, (tuple, list)):
        return type(value)(_to_device(item, device) for item in value)
    return value


def _set_sampler_epoch(loader, epoch: int) -> None:
    sampler = getattr(loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def _train_epoch(
    model: nn.Module,
    bundle: DataBundle,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    context: DistributedContext,
    stage: str,
    epoch: int,
) -> float:
    if stage == "stage2":
        configure_stage2_trainable(model)
    else:
        model.train()
    _set_sampler_epoch(bundle.train, epoch)
    if bundle.auxiliary is not None:
        _set_sampler_epoch(bundle.auxiliary, epoch)
        auxiliary_batches = iter(bundle.auxiliary)
    else:
        auxiliary_batches = None

    total = torch.zeros(2, dtype=torch.float64, device=context.device)
    for id_images, labels in bundle.train:
        id_images = _to_device(id_images, context.device)
        labels = labels.to(context.device, non_blocking=True).long()
        if auxiliary_batches is not None:
            try:
                auxiliary_batch = next(auxiliary_batches)
            except StopIteration:
                auxiliary_batches = iter(bundle.auxiliary)
                try:
                    auxiliary_batch = next(auxiliary_batches)
                except StopIteration as error:
                    raise RuntimeError("auxiliary loader produced no batches") from error
        if stage == "stage1":
            ood_images, _ = auxiliary_batch
            ood_images = ood_images.to(context.device, non_blocking=True)
            values = pascl_stage1_loss(model, id_images, labels, ood_images, bundle.class_counts, config)
        elif stage == "stage2":
            values = pascl_stage2_loss(model, id_images, labels, bundle.class_counts, config)
        else:
            ood_images, _ = auxiliary_batch
            ood_images = ood_images.to(context.device, non_blocking=True)
            values = cocl_loss(model, id_images, labels, ood_images, config)

        loss = values["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total[0] += float(loss.detach()) * labels.numel()
        total[1] += labels.numel()

    if context.distributed:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    if total[1].item() == 0:
        raise RuntimeError("training loader produced no batches")
    return float((total[0] / total[1]).item())


@torch.no_grad()
def _validation_accuracy(
    model: nn.Module,
    bundle: DataBundle,
    config: dict[str, Any],
    context: DistributedContext,
) -> float:
    model.eval()
    evaluation_model = unwrap_model(model)
    if context.distributed:
        # Uneven validation shards must not trigger DDP broadcasts per batch.
        for buffer in evaluation_model.buffers():
            dist.broadcast(buffer, src=0)
    totals = torch.zeros(2, dtype=torch.float64, device=context.device)
    num_classes = int(config["num_classes"])
    for images, labels in bundle.validation:
        images = images.to(context.device, non_blocking=True)
        labels = labels.to(context.device, non_blocking=True).long()
        logits = evaluation_model(images)[:, :num_classes]
        totals[0] += (logits.argmax(dim=1) == labels).sum()
        totals[1] += labels.numel()
    if context.distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if totals[1].item() == 0:
        raise ValueError("validation loader produced no samples")
    return float((totals[0] / totals[1]).item())


def _append_metrics(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        json.dump(values, handle, sort_keys=True)
        handle.write("\n")


def _train_stage(
    model: nn.Module,
    bundle: DataBundle,
    config: dict[str, Any],
    context: DistributedContext,
    run_dir: Path,
    stage: str,
    resume: bool,
) -> Path:
    manifest = read_manifest(run_dir)
    entry = manifest["stages"][stage]
    stage_dir = run_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    settings = config["stage2"] if stage == "stage2" else config["training"]
    epochs = int(settings["epochs"])
    parameters = configure_stage2_trainable(model) if stage == "stage2" else model.parameters()
    optimizer = _optimizer(parameters, settings)
    scheduler = _scheduler(optimizer, settings)
    start_epoch = 0
    best_metric = float("-inf")

    if resume and entry["status"] == "completed":
        if stage == "stage1":
            relative = entry.get("latest_checkpoint") or entry.get("best_checkpoint")
        else:
            relative = entry.get("best_checkpoint") or entry.get("latest_checkpoint")
        checkpoint = run_dir / relative
        load_checkpoint(checkpoint, model, expected_config=config, map_location=context.device)
        return checkpoint
    if resume and entry.get("latest_checkpoint"):
        payload = load_checkpoint(
            run_dir / entry["latest_checkpoint"],
            model,
            optimizer,
            scheduler,
            expected_config=config,
            restore_rng=True,
            rng_rank=context.rank,
            map_location=context.device,
        )
        start_epoch = int(payload["epoch"]) + 1
        best_metric = float(payload["best_metric"])

    if context.is_main:
        update_stage(run_dir, stage, "running")
    barrier()
    latest_path = stage_dir / "latest.pt"
    best_path = stage_dir / "best.pt"
    for epoch in range(start_epoch, epochs):
        train_loss = _train_epoch(model, bundle, optimizer, config, context, stage, epoch)
        validation_accuracy = _validation_accuracy(model, bundle, config, context)
        if scheduler is not None:
            scheduler.step()
        improved = validation_accuracy > best_metric
        best_metric = max(best_metric, validation_accuracy)
        rng_states = _gather_rng_states(context)
        if context.is_main:
            save_checkpoint(
                latest_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_metric,
                config,
                stage,
                rng_state=rng_states,
            )
            if improved:
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_metric,
                    config,
                    stage,
                    rng_state=rng_states,
                )
            latest_relative = latest_path.relative_to(run_dir).as_posix()
            best_relative = best_path.relative_to(run_dir).as_posix()
            update_stage(
                run_dir,
                stage,
                "running",
                latest_checkpoint=latest_relative,
                best_checkpoint=best_relative if best_path.is_file() else None,
                best_metric=best_metric,
            )
            _append_metrics(
                stage_dir / "metrics.jsonl",
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_accuracy": validation_accuracy,
                    "best_validation_accuracy": best_metric,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                },
            )
    barrier()
    if context.is_main:
        best_relative = best_path.relative_to(run_dir).as_posix() if best_path.is_file() else latest_path.relative_to(run_dir).as_posix()
        update_stage(
            run_dir,
            stage,
            "completed",
            latest_checkpoint=latest_path.relative_to(run_dir).as_posix(),
            best_checkpoint=best_relative,
            best_metric=best_metric,
        )
    barrier()
    if stage == "stage1":
        return latest_path
    return best_path if best_path.is_file() else latest_path


def _attach_data_contract(config: dict[str, Any], bundle: DataBundle) -> None:
    counts = [int(value) for value in bundle.class_counts]
    existing = config.get("class_counts")
    if existing is not None and list(existing) != counts:
        raise ValueError("current dataset class counts do not match the saved run configuration")
    partition = build_class_partition(config["dataset"], counts)
    config["class_counts"] = counts
    config["class_partition"] = partition.as_dict()


def run_training(
    config: dict[str, Any],
    run_dir: Path,
    context: DistributedContext,
    resume: bool,
) -> None:
    first_stage = "stage1" if config["base_method"] == "pascl" else "main"
    bundle = build_training_data(config, context, first_stage)
    _attach_data_contract(config, bundle)
    if resume:
        saved = read_yaml(run_dir / "config.yaml")
        if comparable_config(saved) != comparable_config(config):
            raise ValueError("resume configuration does not match the saved run configuration")
    if context.is_main:
        if not resume and run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"run directory is not empty: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        if not resume:
            if (run_dir / "manifest.json").exists():
                raise FileExistsError(f"run directory already exists: {run_dir}")
            initialize_manifest(run_dir, config)
        save_config(config, run_dir / "config.yaml")
    barrier()

    model = _build_model(config, context)
    first_checkpoint = _train_stage(model, bundle, config, context, run_dir, first_stage, resume)
    if config["base_method"] == "pascl":
        model = _build_stage2_model(config, first_checkpoint, context)
        stage2_bundle = build_training_data(config, context, "stage2")
        if stage2_bundle.class_counts != bundle.class_counts:
            raise ValueError("PASCL stages produced different class counts")
        _train_stage(model, stage2_bundle, config, context, run_dir, "stage2", resume)
