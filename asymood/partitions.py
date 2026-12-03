from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class ClassPartition:
    head: tuple[int, ...]
    medium: tuple[int, ...]
    tail: tuple[int, ...]

    def tensor(self, group: str, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.tensor(getattr(self, group), dtype=torch.long, device=device)

    def as_dict(self) -> dict[str, list[int]]:
        return {"head": list(self.head), "medium": list(self.medium), "tail": list(self.tail)}


def _counts_tensor(counts: Iterable[int] | torch.Tensor) -> torch.Tensor:
    values = torch.as_tensor(list(counts) if not isinstance(counts, torch.Tensor) else counts, dtype=torch.long)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("class counts must be a non-empty one-dimensional sequence")
    if torch.any(values < 0):
        raise ValueError("class counts must be non-negative")
    return values


def cifar_frequency_partition(
    counts: Iterable[int] | torch.Tensor,
    head_fraction: float = 0.4,
    tail_fraction: float = 0.4,
) -> ClassPartition:
    values = _counts_tensor(counts)
    if not 0 < head_fraction < 1 or not 0 < tail_fraction < 1:
        raise ValueError("partition fractions must lie in (0, 1)")
    if head_fraction + tail_fraction >= 1:
        raise ValueError("head and tail fractions must leave a medium group")

    class_ids = list(range(values.numel()))
    ordered = sorted(class_ids, key=lambda index: (-int(values[index]), index))
    head_count = int(values.numel() * head_fraction)
    tail_count = int(values.numel() * tail_fraction)
    if head_count == 0 or tail_count == 0:
        raise ValueError("the class count is too small for the requested partition")

    head = tuple(sorted(ordered[:head_count]))
    tail = tuple(sorted(ordered[-tail_count:]))
    medium = tuple(sorted(set(class_ids) - set(head) - set(tail)))
    return ClassPartition(head=head, medium=medium, tail=tail)


def imagenet_lt_partition(counts: Iterable[int] | torch.Tensor) -> ClassPartition:
    values = _counts_tensor(counts)
    head = tuple(torch.where(values > 100)[0].tolist())
    medium = tuple(torch.where((values >= 20) & (values <= 100))[0].tolist())
    tail = tuple(torch.where(values < 20)[0].tolist())
    return ClassPartition(head=head, medium=medium, tail=tail)


def build_class_partition(dataset: str, counts: Iterable[int] | torch.Tensor) -> ClassPartition:
    if dataset in {"cifar10", "cifar100"}:
        return cifar_frequency_partition(counts)
    if dataset == "imagenet":
        return imagenet_lt_partition(counts)
    raise ValueError(f"unsupported dataset: {dataset}")
