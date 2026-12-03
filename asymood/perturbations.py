from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class EHNOResult:
    loss: torch.Tensor
    selected_mask: torch.Tensor
    perturbed_features: torch.Tensor
    perturbed_logits: torch.Tensor
    clean_loss: torch.Tensor
    hard_loss: torch.Tensor | None

    @property
    def selected_count(self) -> int:
        return int(self.selected_mask.sum().item())


@dataclass
class EDFTResult:
    features: torch.Tensor
    delta: torch.Tensor
    steps: int


def _class_tensor(classes: torch.Tensor | list[int] | tuple[int, ...], device: torch.device) -> torch.Tensor:
    result = torch.as_tensor(classes, dtype=torch.long, device=device)
    if result.ndim != 1:
        raise ValueError("classes must be one-dimensional")
    return result


def class_membership(labels: torch.Tensor, classes: torch.Tensor | list[int] | tuple[int, ...]) -> torch.Tensor:
    values = _class_tensor(classes, labels.device)
    if values.numel() == 0:
        return torch.zeros_like(labels, dtype=torch.bool)
    return torch.isin(labels, values)


def _validated_head_classes(
    classes: torch.Tensor | list[int] | tuple[int, ...],
    num_id_classes: int,
    device: torch.device,
) -> torch.Tensor:
    if num_id_classes <= 0:
        raise ValueError("num_id_classes must be positive")
    head = _class_tensor(classes, device)
    if head.numel() == 0:
        raise ValueError("head_classes must be non-empty")
    if head.unique().numel() != head.numel():
        raise ValueError("head_classes must not contain duplicates")
    if torch.any(head < 0) or torch.any(head >= num_id_classes):
        raise ValueError("head_classes must index only the first K ID logits")
    return head


def select_head_near(
    logits: torch.Tensor,
    num_id_classes: int,
    head_classes: torch.Tensor | list[int] | tuple[int, ...],
) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] < num_id_classes:
        raise ValueError("logits do not contain all ID classes")
    head = _validated_head_classes(head_classes, num_id_classes, logits.device)
    predictions = logits[:, :num_id_classes].argmax(dim=1)
    return class_membership(predictions, head)


def _normalized_l2(gradient: torch.Tensor) -> torch.Tensor:
    flat = gradient.flatten(start_dim=1)
    norm = flat.norm(p=2, dim=1).clamp_min(torch.finfo(flat.dtype).eps)
    return gradient / norm.view(-1, *([1] * (gradient.ndim - 1)))


def _mean_loss(
    loss_fn: Callable[..., torch.Tensor],
    logits: torch.Tensor,
    targets: torch.Tensor | None,
) -> torch.Tensor:
    value = loss_fn(logits) if targets is None else loss_fn(logits, targets)
    return value.mean() if value.ndim else value


def ehno_loss(
    features: torch.Tensor,
    classifier: Callable[[torch.Tensor], torch.Tensor],
    loss_fn: Callable[..., torch.Tensor],
    num_id_classes: int,
    head_classes: torch.Tensor | list[int] | tuple[int, ...],
    radius: float,
    targets: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> EHNOResult:
    """Apply EHNO (Eqs. 4-7): ID-only selection, head-score ascent, OOD loss.

    The inner direction is detached; the outer loss still updates both the
    encoder and classifier. Clean and hard OOD means are weighted by count.
    """
    if radius < 0:
        raise ValueError("EHNO radius must be non-negative")
    if temperature <= 0:
        raise ValueError("EHNO temperature must be positive")
    clean_logits = classifier(features)
    clean_loss = _mean_loss(loss_fn, clean_logits, targets)
    selected = select_head_near(clean_logits.detach(), num_id_classes, head_classes)
    if not bool(selected.any()):
        empty_features = features[:0]
        empty_logits = clean_logits[:0]
        return EHNOResult(clean_loss, selected, empty_features, empty_logits, clean_loss, None)

    if radius == 0:
        delta = torch.zeros_like(features[selected])
    else:
        inner = features[selected].detach().requires_grad_(True)
        head = _validated_head_classes(head_classes, num_id_classes, inner.device)
        head_score = torch.logsumexp(classifier(inner)[:, head] / temperature, dim=1).sum()
        gradient = torch.autograd.grad(head_score, inner, create_graph=False, retain_graph=False)[0]
        delta = radius * _normalized_l2(gradient)
    hard_features = features[selected] + delta.detach()
    hard_logits = classifier(hard_features)
    hard_targets = None if targets is None else targets[selected]
    hard_loss = _mean_loss(loss_fn, hard_logits, hard_targets)

    clean_count = features.shape[0]
    hard_count = hard_features.shape[0]
    clean_weight = clean_count / float(clean_count + hard_count)
    combined = clean_weight * clean_loss + (1.0 - clean_weight) * hard_loss
    return EHNOResult(combined, selected, hard_features, hard_logits, clean_loss, hard_loss)


def edft_features(
    features: torch.Tensor,
    labels: torch.Tensor,
    tail_classes: torch.Tensor | list[int] | tuple[int, ...],
    objective_fn: Callable[[torch.Tensor], torch.Tensor],
    radius: float,
    steps: int = 10,
    step_size: float = 0.01,
) -> EDFTResult:
    """Apply EDFT (Eqs. 8-11) with zero-start, tail-only projected L2 ascent.

    objective_fn receives the full ID feature batch so the base method can
    retain its classification and representation losses during the search.
    """
    if radius < 0:
        raise ValueError("EDFT radius must be non-negative")
    if steps < 0 or step_size < 0:
        raise ValueError("EDFT steps and step size must be non-negative")

    tail_mask = class_membership(labels, tail_classes)
    delta = torch.zeros_like(features)
    if radius == 0 or steps == 0 or not bool(tail_mask.any()):
        return EDFTResult(features, delta, 0)

    view_shape = (-1,) + (1,) * (features.ndim - 1)
    mask = tail_mask.view(view_shape)
    base = features.detach()
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        candidate = base + delta * mask
        objective = objective_fn(candidate)
        gradient = torch.autograd.grad(objective, delta, create_graph=False, retain_graph=False)[0]
        updated = delta + step_size * _normalized_l2(gradient) * mask
        flat = updated.flatten(start_dim=1)
        norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(torch.finfo(flat.dtype).eps)
        factor = torch.clamp(radius / norm, max=1.0)
        delta = (flat * factor).view_as(updated) * mask

    detached_delta = delta.detach()
    return EDFTResult(features + detached_delta, detached_delta, steps)
