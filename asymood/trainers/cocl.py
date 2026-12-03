from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from ..models.cocl import COCLModel
from ..perturbations import edft_features, ehno_loss


def _api(model: nn.Module) -> COCLModel:
    value = model.module if hasattr(model, "module") else model
    if not isinstance(value, COCLModel):
        raise TypeError("COCL trainer received an incompatible model")
    return value


def _features(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    return model(inputs, return_features=True) if hasattr(model, "module") else model.forward_features(inputs)


def _classes(config: dict[str, Any], group: str, device: torch.device) -> torch.Tensor:
    try:
        values = config["class_partition"][group]
    except KeyError as error:
        raise KeyError(f"configuration has no {group} class partition") from error
    return torch.as_tensor(values, dtype=torch.long, device=device)


def _enabled(config: dict[str, Any], component: str) -> bool:
    selection = config.get("components", "all")
    return selection == "all" or selection == component


def tail_labels_to_prototype_indices(
    labels: torch.Tensor,
    tail_classes: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    mapping = torch.full((num_classes,), -1, dtype=torch.long, device=labels.device)
    mapping[tail_classes] = torch.arange(tail_classes.numel(), device=labels.device)
    targets = mapping[labels]
    if torch.any(targets < 0):
        raise ValueError("prototype targets contain a non-tail label")
    return targets


def _prototype_loss(
    model: COCLModel,
    id_features: torch.Tensor,
    labels: torch.Tensor,
    ood_features: torch.Tensor,
    tail_classes: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    mask = torch.isin(labels, tail_classes)
    if not bool(mask.any()):
        return id_features.sum() * 0.0 + model.tail_prototypes.sum() * 0.0
    if model.tail_prototypes.shape[0] != tail_classes.numel():
        raise ValueError("tail prototype count does not match the class partition")
    targets = tail_labels_to_prototype_indices(labels[mask], tail_classes, model.num_classes)
    logits = model.tail_prototype_logits(id_features[mask], ood_features, temperature)
    return F.cross_entropy(logits, targets)


def _head_debias_loss(
    id_features: torch.Tensor,
    labels: torch.Tensor,
    ood_features: torch.Tensor,
    head_classes: torch.Tensor,
    margin: float,
    negative_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = torch.isin(labels, head_classes)
    if not bool(mask.any()) or ood_features.shape[0] == 0:
        return id_features.sum() * 0.0
    head = id_features[mask]
    with torch.no_grad():
        positive_indices = torch.cdist(ood_features.detach(), ood_features.detach()).argmax(dim=1)
        if negative_indices is None:
            negative_indices = torch.randint(
                low=0,
                high=head.shape[0],
                size=(ood_features.shape[0],),
                device=id_features.device,
            )
    return F.triplet_margin_loss(
        ood_features,
        ood_features[positive_indices],
        head[negative_indices],
        margin=margin,
    )


def cocl_loss(
    model: nn.Module,
    id_inputs: torch.Tensor,
    labels: torch.Tensor,
    ood_inputs: torch.Tensor,
    config: dict[str, Any],
) -> dict[str, torch.Tensor | float]:
    api = _api(model)
    num_classes = int(config["num_classes"])
    labels = labels.long()
    head_classes = _classes(config, "head", labels.device)
    tail_classes = _classes(config, "tail", labels.device)
    loss_config = config["loss"]
    perturbation_config = config["asymood"]

    features = _features(model, torch.cat([id_inputs, ood_inputs], dim=0))
    id_count = id_inputs.shape[0]
    clean_id_features = features[:id_count]
    ood_features = features[id_count:]
    ood_targets = torch.full((ood_features.shape[0],), num_classes, dtype=torch.long, device=labels.device)

    prototype_temperature = float(loss_config["prototype_temperature"])
    margin = float(loss_config["debias_margin"])
    prototype_weight = float(loss_config["prototype_weight"])
    debias_weight = float(loss_config["debias_weight"])
    head_count = int(torch.isin(labels, head_classes).sum().item())
    debias_negative_indices = None
    if head_count > 0 and ood_features.shape[0] > 0:
        debias_negative_indices = torch.randint(
            low=0,
            high=head_count,
            size=(ood_features.shape[0],),
            device=labels.device,
        )

    def id_objective(candidate: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(api.forward_classifier(candidate), labels)
        prototype = _prototype_loss(api, candidate, labels, ood_features.detach(), tail_classes, prototype_temperature)
        debias = _head_debias_loss(
            candidate,
            labels,
            ood_features.detach(),
            head_classes,
            margin,
            debias_negative_indices,
        )
        return ce + prototype_weight * prototype + debias_weight * debias

    if _enabled(config, "edft"):
        id_features = edft_features(
            clean_id_features,
            labels,
            tail_classes,
            id_objective,
            radius=float(perturbation_config["edft_radius"]),
            steps=int(perturbation_config["edft_steps"]),
            step_size=float(perturbation_config["edft_step_size"]),
        ).features
    else:
        id_features = clean_id_features

    classification = F.cross_entropy(api.forward_classifier(id_features), labels)
    prototype = _prototype_loss(api, id_features, labels, ood_features, tail_classes, prototype_temperature)
    debias = _head_debias_loss(
        id_features,
        labels,
        ood_features,
        head_classes,
        margin,
        debias_negative_indices,
    )

    if _enabled(config, "ehno"):
        result = ehno_loss(
            ood_features,
            api.forward_classifier,
            F.cross_entropy,
            num_classes,
            head_classes,
            float(perturbation_config["ehno_radius"]),
            targets=ood_targets,
            temperature=float(perturbation_config.get("ehno_temperature", 1.0)),
        )
        ocl = result.loss
        selected_count = float(result.selected_count)
    else:
        ocl = F.cross_entropy(api.forward_classifier(ood_features), ood_targets)
        selected_count = 0.0

    total = (
        classification
        + float(loss_config["ocl_weight"]) * ocl
        + prototype_weight * prototype
        + debias_weight * debias
    )
    return {
        "loss": total,
        "classification": classification,
        "ocl": ocl,
        "prototype": prototype,
        "debias": debias,
        "ehno_selected": selected_count,
    }
