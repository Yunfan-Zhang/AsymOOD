from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset
from torchvision import transforms

from ..distributed import DistributedContext
from .datasets import ImageListDataset, ImbalancedCIFAR, SCOODDataset, TinyImages, TwoViewTransform


METADATA_ROOT = Path(__file__).resolve().parents[2] / "metadata"
SC_OOD_DATASETS = ("cifar10", "cifar100", "tin", "lsun", "svhn", "texture", "places365")


@dataclass
class DataBundle:
    train: DataLoader | None
    auxiliary: DataLoader | None
    validation: DataLoader
    class_counts: list[int]
    ood: dict[str, DataLoader]


class DistributedEvalSampler(Sampler[int]):
    def __init__(self, dataset, rank: int, world_size: int):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        remaining = max(0, len(self.dataset) - self.rank)
        return (remaining + self.world_size - 1) // self.world_size


def training_transform(dataset: str, base_method: str | None = None):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if dataset in {"cifar10", "cifar100"}:
        operations = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
        ]
        if base_method == "cocl":
            operations.append(normalize)
        return transforms.Compose(operations)
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )


def evaluation_transform(dataset: str, base_method: str | None = None):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if dataset in {"cifar10", "cifar100"}:
        operations = [transforms.ToTensor()]
        if base_method == "cocl":
            operations.append(normalize)
        return transforms.Compose(operations)
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])


def _loader(
    dataset,
    batch_size: int,
    workers: int,
    context: DistributedContext,
    shuffle: bool,
    drop_last: bool = False,
) -> DataLoader:
    sampler = None
    if context.distributed:
        if shuffle:
            sampler = DistributedSampler(dataset, num_replicas=context.world_size, rank=context.rank, shuffle=True)
        else:
            sampler = DistributedEvalSampler(dataset, rank=context.rank, world_size=context.world_size)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=int(workers),
        pin_memory=context.device.type == "cuda",
        drop_last=drop_last,
        persistent_workers=False,
    )


def _per_rank(value: int, context: DistributedContext, name: str) -> int:
    value = int(value)
    if not context.distributed:
        return value
    if value % context.world_size != 0:
        raise ValueError(f"{name}={value} must be divisible by world size {context.world_size}")
    return value // context.world_size


def _per_rank_workers(workers: int, context: DistributedContext) -> int:
    workers = int(workers)
    if not context.distributed:
        return workers
    return (workers + context.world_size - 1) // context.world_size


def _data_path(config: dict, key: str, default: str = "") -> Path:
    root = Path(config["data_root"]).expanduser().resolve()
    value = config.get("data", {}).get(key, default)
    path = Path(value).expanduser() if value else root
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _id_datasets(config: dict, train_transform_value, eval_transform_value):
    dataset = config["dataset"]
    if dataset in {"cifar10", "cifar100"}:
        root = _data_path(config, "cifar_root")
        train_set = ImbalancedCIFAR(
            root,
            dataset,
            train=True,
            transform=train_transform_value,
            imbalance_ratio=float(config["data"]["imbalance_ratio"]),
        )
        validation_set = ImbalancedCIFAR(root, dataset, train=False, transform=eval_transform_value)
    else:
        root = _data_path(config, "imagenet_root")
        train_set = ImageListDataset(root, METADATA_ROOT / "ImageNet_LT_train.txt", train_transform_value)
        validation_set = ImageListDataset(root, METADATA_ROOT / "ImageNet_LT_val.txt", eval_transform_value)
    return train_set, validation_set


def build_training_data(config: dict, context: DistributedContext, stage: str) -> DataBundle:
    train_transform_value = training_transform(config["dataset"], config["base_method"])
    if config["base_method"] == "pascl" and stage == "stage1":
        train_transform_value = TwoViewTransform(train_transform_value)
    eval_transform_value = evaluation_transform(config["dataset"], config["base_method"])
    train_set, validation_set = _id_datasets(config, train_transform_value, eval_transform_value)

    stage_config = config["stage2"] if stage == "stage2" else config["data"]
    train_batch_size = stage_config.get("batch_size", config["data"]["train_batch_size"])
    workers = _per_rank_workers(config["workers"], context)
    train_loader = _loader(
        train_set,
        _per_rank(train_batch_size, context, "train batch size"),
        workers,
        context,
        shuffle=True,
        drop_last=True,
    )
    validation_loader = _loader(
        validation_set,
        _per_rank(config["data"]["eval_batch_size"], context, "evaluation batch size"),
        workers,
        context,
        shuffle=False,
    )

    auxiliary_loader = None
    if stage != "stage2":
        if config["dataset"] in {"cifar10", "cifar100"}:
            auxiliary_set = TinyImages(
                _data_path(config, "aux_root"),
                training_transform(config["dataset"], config["base_method"]),
                limit=int(config["auxiliary_samples"]),
            )
        else:
            auxiliary_source = ImageListDataset(
                _data_path(config, "aux_root", "ImageNet-Extra"),
                METADATA_ROOT / "imagenet_extra_1k_wnid_list_picture.txt",
                training_transform(config["dataset"], config["base_method"]),
                default_label=int(config["num_classes"]),
            )
            auxiliary_count = min(int(config["auxiliary_samples"]), len(auxiliary_source))
            auxiliary_set = Subset(auxiliary_source, range(auxiliary_count))
        auxiliary_loader = _loader(
            auxiliary_set,
            _per_rank(config["data"]["ood_batch_size"], context, "OOD batch size"),
            workers,
            context,
            shuffle=True,
            drop_last=True,
        )

    return DataBundle(train_loader, auxiliary_loader, validation_loader, train_set.class_counts, {})


def build_evaluation_data(config: dict, context: DistributedContext) -> DataBundle:
    transform = evaluation_transform(config["dataset"], config["base_method"])
    _, validation_set = _id_datasets(
        config,
        training_transform(config["dataset"], config["base_method"]),
        transform,
    )
    workers = _per_rank_workers(config["workers"], context)
    validation_loader = _loader(
        validation_set,
        _per_rank(config["data"]["eval_batch_size"], context, "evaluation batch size"),
        workers,
        context,
        shuffle=False,
    )
    ood_loaders: dict[str, DataLoader] = {}
    if config["dataset"] in {"cifar10", "cifar100"}:
        root = _data_path(config, "scood_root", "SCOOD")
        for name in SC_OOD_DATASETS:
            if name == config["dataset"]:
                continue
            list_path = root / "data" / "imglist" / f"benchmark_{config['dataset']}" / f"test_{name}.txt"
            if not list_path.is_file():
                raise FileNotFoundError(f"required SC-OOD test list not found: {list_path}")
            ood_loaders[name] = _loader(
                SCOODDataset(root, config["dataset"], name, transform),
                _per_rank(config["data"]["eval_batch_size"], context, "evaluation batch size"),
                workers,
                context,
                shuffle=False,
            )
    else:
        ood_set = ImageListDataset(
            _data_path(config, "ood_root", "ImageNet-1k-OOD"),
            METADATA_ROOT / "imagenet_ood_test_1k_wnid_list_picture.txt",
            transform,
            default_label=-1,
        )
        ood_loaders["imagenet-1k-ood"] = _loader(
            ood_set,
            _per_rank(config["data"]["eval_batch_size"], context, "evaluation batch size"),
            workers,
            context,
            shuffle=False,
        )
    return DataBundle(None, None, validation_loader, validation_set.class_counts, ood_loaders)
