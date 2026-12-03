from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from ..losses import logit_adjusted_logits, outlier_exposure_loss, tail_ood_contrastive_loss
from ..partitions import build_class_partition
from ..perturbations import edft_features, ehno_loss


def _api(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _features(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    return model(inputs, return_features=True) if hasattr(model, "module") else model.forward_features(inputs)


def _component_flags(config: dict[str, Any]) -> tuple[bool, bool]:
    selection = str(config.get("components", "all"))
    if selection not in {"all", "ehno", "edft", "none"}:
        raise ValueError(f"unsupported component selection: {selection}")
    return selection in {"all", "edft"}, selection in {"all", "ehno"}


def _partition_classes(
    config: dict[str, Any],
    class_counts: Sequence[int] | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    partition = build_class_partition(config["dataset"], class_counts)
    return partition.tensor("head", device), partition.tensor("tail", device)


def _split_views(id_views) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(id_views, torch.Tensor):
        if id_views.ndim != 5 or id_views.shape[1] != 2:
            raise ValueError("ID views must have shape [batch, 2, C, H, W]")
        return id_views[:, 0], id_views[:, 1]
    if len(id_views) != 2:
        raise ValueError("PASCL stage 1 requires exactly two ID views")
    return id_views[0], id_views[1]


def _tail_contrastive(
    model: nn.Module,
    id_features: torch.Tensor,
    batch_size: int,
    labels: torch.Tensor,
    tail_classes: torch.Tensor,
    ood_projection: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    mask = torch.isin(labels, tail_classes)
    if not bool(mask.any()):
        return id_features.sum() * 0.0 + ood_projection.sum() * 0.0
    projection = model.forward_projection(id_features)
    first = projection[:batch_size][mask]
    second = projection[batch_size:][mask]
    return tail_ood_contrastive_loss(
        torch.stack([first, second], dim=1),
        ood_projection,
        labels[mask],
        temperature,
    )


def pascl_stage1_loss(
    model: nn.Module,
    id_views,
    labels: torch.Tensor,
    ood_inputs: torch.Tensor,
    class_counts: Sequence[int] | torch.Tensor,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    first, second = _split_views(id_views)
    if first.shape[0] != labels.numel() or second.shape[0] != labels.numel():
        raise ValueError("ID views and labels have different batch sizes")
    if ood_inputs.shape[0] == 0:
        raise ValueError("PASCL stage 1 requires a non-empty OOD batch")
    api = _api(model)
    use_edft, use_ehno = _component_flags(config)
    loss_config = config["loss"]
    perturbation_config = config["asymood"]
    batch_size = labels.numel()
    features = _features(model, torch.cat([first, second, ood_inputs], dim=0))
    id_features = features[: 2 * batch_size]
    ood_features = features[2 * batch_size :]
    labels_two_views = labels.repeat(2)
    head_classes, tail_classes = _partition_classes(config, class_counts, labels.device)
    temperature = float(loss_config["temperature"])
    contrastive_weight = float(loss_config["contrastive_weight"])

    if use_edft:
        fixed_ood_projection = api.forward_projection(ood_features).detach()

        def id_objective(candidate: torch.Tensor) -> torch.Tensor:
            classification = F.cross_entropy(api.forward_classifier(candidate), labels_two_views)
            contrastive = _tail_contrastive(
                api,
                candidate,
                batch_size,
                labels,
                tail_classes,
                fixed_ood_projection,
                temperature,
            )
            return classification + contrastive_weight * contrastive

        id_features = edft_features(
            id_features,
            labels_two_views,
            tail_classes,
            id_objective,
            radius=float(perturbation_config["edft_radius"]),
            steps=int(perturbation_config["edft_steps"]),
            step_size=float(perturbation_config["edft_step_size"]),
        ).features

    classification = F.cross_entropy(api.forward_classifier(id_features), labels_two_views)
    if use_ehno:
        oe = ehno_loss(
            ood_features,
            api.forward_classifier,
            outlier_exposure_loss,
            int(config["num_classes"]),
            head_classes,
            float(perturbation_config["ehno_radius"]),
            temperature=float(perturbation_config.get("ehno_temperature", 1.0)),
        ).loss
    else:
        oe = outlier_exposure_loss(api.forward_classifier(ood_features))
    contrastive = _tail_contrastive(
        api,
        id_features,
        batch_size,
        labels,
        tail_classes,
        api.forward_projection(ood_features),
        temperature,
    )
    total = classification + float(loss_config["ood_weight"]) * oe + contrastive_weight * contrastive
    return {"loss": total, "classification": classification, "oe": oe, "contrastive": contrastive}


def configure_stage2_trainable(model: nn.Module) -> tuple[nn.Parameter, ...]:
    api = _api(model)
    api.eval()
    allowed: set[int] = set()
    for module in api.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.train()
            allowed.update(id(parameter) for parameter in module.parameters(recurse=False))
    api.classifier.train()
    allowed.update(id(parameter) for parameter in api.classifier.parameters())
    for parameter in api.parameters():
        parameter.requires_grad_(id(parameter) in allowed)
    unexpected = [
        name for name, parameter in api.named_parameters() if parameter.requires_grad and id(parameter) not in allowed
    ]
    missing = [
        name for name, parameter in api.named_parameters() if id(parameter) in allowed and not parameter.requires_grad
    ]
    if unexpected or missing:
        raise RuntimeError(f"invalid PASCL stage-2 freeze state: unexpected={unexpected}, missing={missing}")
    trainable = tuple(parameter for parameter in api.parameters() if parameter.requires_grad)
    if not trainable:
        raise RuntimeError("PASCL stage 2 has no trainable parameters")
    return trainable


def pascl_stage2_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    class_counts: Sequence[int] | torch.Tensor,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    api = _api(model)
    use_edft, _ = _component_flags(config)
    perturbation_config = config["asymood"]
    features = _features(model, inputs)
    counts = torch.as_tensor(class_counts, device=labels.device, dtype=features.dtype)
    tau = float(config["stage2"]["logit_tau"])

    if use_edft:
        _, tail_classes = _partition_classes(config, class_counts, labels.device)

        def id_objective(candidate: torch.Tensor) -> torch.Tensor:
            logits = logit_adjusted_logits(api.forward_classifier(candidate), counts, tau)
            return F.cross_entropy(logits, labels)

        features = edft_features(
            features,
            labels,
            tail_classes,
            id_objective,
            radius=float(perturbation_config["edft_radius"]),
            steps=int(perturbation_config["edft_steps"]),
            step_size=float(perturbation_config["edft_step_size"]),
        ).features

    logits = api.forward_classifier(features)
    adjusted = logit_adjusted_logits(logits, counts, tau)
    loss = F.cross_entropy(adjusted, labels)
    return {"loss": loss, "classification": loss, "logits": logits, "adjusted_logits": adjusted}
