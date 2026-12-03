from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, CIFAR100


class TwoViewTransform:
    def __init__(self, transform: Callable):
        self.transform = transform

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(image), self.transform(image)


class ImbalancedCIFAR(Dataset):
    def __init__(
        self,
        root: str | Path,
        name: str,
        train: bool,
        transform: Callable | None,
        imbalance_ratio: float = 0.01,
    ):
        if name not in {"cifar10", "cifar100"}:
            raise ValueError(f"unsupported CIFAR dataset: {name}")
        if not 0 < imbalance_ratio <= 1:
            raise ValueError("imbalance_ratio must lie in (0, 1]")
        dataset_type = CIFAR10 if name == "cifar10" else CIFAR100
        base = dataset_type(root=str(root), train=train, transform=None, download=False)
        self.transform = transform
        self.classes = base.classes
        self.num_classes = len(self.classes)

        data = np.asarray(base.data)
        targets = np.asarray(base.targets, dtype=np.int64)
        if train:
            maximum = len(targets) / self.num_classes
            desired = [
                int(maximum * (imbalance_ratio ** (class_index / (self.num_classes - 1.0))))
                for class_index in range(self.num_classes)
            ]
            selected: list[np.ndarray] = []
            for class_index, count in enumerate(desired):
                indices = np.flatnonzero(targets == class_index)
                selected.append(indices[:count])
            keep = np.concatenate(selected)
            data = data[keep]
            targets = targets[keep]

        self.data = data
        self.targets = targets.tolist()
        self.class_counts = np.bincount(targets, minlength=self.num_classes).astype(np.int64).tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index])


class TinyImages(Dataset):
    def __init__(self, root: str | Path, transform: Callable | None, limit: int | None = None):
        root_path = Path(root)
        candidates = (
            root_path / "Tiny_Images_Dataset" / "300K_random_images.npy",
            root_path / "300K_random_images.npy",
        )
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            rendered = " or ".join(str(path) for path in candidates)
            raise FileNotFoundError(f"TinyImages array not found at {rendered}")
        self.data = np.load(source, mmap_mode="r")
        self.transform = transform
        self.length = len(self.data) if limit is None else min(int(limit), len(self.data))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(np.asarray(self.data[index]))
        if self.transform is not None:
            image = self.transform(image)
        return image, -1


class ImageListDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        list_path: str | Path,
        transform: Callable | None,
        default_label: int | None = None,
    ):
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        with Path(list_path).open("r", encoding="utf-8") as handle:
            for raw in handle:
                tokens = raw.strip().split()
                if not tokens:
                    continue
                if len(tokens) == 1:
                    if default_label is None:
                        raise ValueError(f"missing label in metadata line: {raw.rstrip()}")
                    label = default_label
                else:
                    label = int(tokens[-1])
                self.samples.append((tokens[0], label))
        if not self.samples:
            raise ValueError(f"metadata list is empty: {list_path}")
        labels = np.asarray([label for _, label in self.samples], dtype=np.int64)
        non_negative = labels[labels >= 0]
        classes = int(non_negative.max()) + 1 if non_negative.size else 0
        self.class_counts = np.bincount(non_negative, minlength=classes).astype(np.int64).tolist()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        relative, label = self.samples[index]
        path = self.root / Path(relative)
        with path.open("rb") as handle:
            image = Image.open(handle).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class SCOODDataset(Dataset):
    def __init__(self, root: str | Path, id_name: str, ood_name: str, transform: Callable | None):
        if id_name not in {"cifar10", "cifar100"}:
            raise ValueError(f"unsupported SC-OOD ID dataset: {id_name}")
        self.root = Path(root)
        self.transform = transform
        self.list_path = self.root / "data" / "imglist" / f"benchmark_{id_name}" / f"test_{ood_name}.txt"
        with self.list_path.open("r", encoding="utf-8") as handle:
            self.lines = [line.rstrip("\n") for line in handle if line.strip()]

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_name, extras_text = self.lines[index].split(" ", 1)
        extras = ast.literal_eval(extras_text)
        semantic_label = int(extras["sc_label"])
        path = self.root / "data" / "images" / image_name
        with path.open("rb") as handle:
            image = Image.open(handle).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, semantic_label
