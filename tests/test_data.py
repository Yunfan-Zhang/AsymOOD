from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from asymood.data.build import evaluation_transform
from asymood.data.datasets import ImageListDataset, SCOODDataset, TinyImages
import asymood.data.build as data_build
from asymood.distributed import DistributedContext


def test_tinyimages_uses_memory_mapping(tmp_path: Path) -> None:
    directory = tmp_path / "Tiny_Images_Dataset"
    directory.mkdir()
    np.save(directory / "300K_random_images.npy", np.zeros((3, 4, 4, 3), dtype=np.uint8))
    dataset = TinyImages(tmp_path, transform=None, limit=2)
    assert isinstance(dataset.data, np.memmap)
    assert len(dataset) == 2


def test_image_list_paths_are_relative_to_resource_root(tmp_path: Path) -> None:
    image_path = tmp_path / "train" / "class" / "image.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(image_path)
    metadata = tmp_path / "list.txt"
    metadata.write_text("train/class/image.jpg 3\n", encoding="utf-8")
    dataset = ImageListDataset(tmp_path, metadata, transform=None)
    image, label = dataset[0]
    assert image.size == (8, 8)
    assert label == 3


def test_sc_ood_semantic_label_parsing(tmp_path: Path) -> None:
    image_dir = tmp_path / "data" / "images"
    list_dir = tmp_path / "data" / "imglist" / "benchmark_cifar10"
    image_dir.mkdir(parents=True)
    list_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(image_dir / "sample.png")
    (list_dir / "test_svhn.txt").write_text("sample.png {'sc_label': 2}\n", encoding="utf-8")
    dataset = SCOODDataset(tmp_path, "cifar10", "svhn", transform=None)
    _, label = dataset[0]
    assert label == 2


def test_imagenet_evaluation_transform_is_deterministic() -> None:
    image = Image.fromarray(np.random.default_rng(2).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    transform = evaluation_transform("imagenet")
    first = transform(image)
    second = transform(image)
    assert first.shape == (3, 224, 224)
    assert torch.equal(first, second)


@pytest.mark.parametrize("id_name", ["cifar10", "cifar100"])
def test_sc_ood_loader_excludes_id_and_requires_all_six_sets(tmp_path, monkeypatch, id_name) -> None:
    validation = torch.utils.data.TensorDataset(torch.zeros(2, 3, 32, 32), torch.zeros(2, dtype=torch.long))
    validation.class_counts = [2]
    monkeypatch.setattr(data_build, "_id_datasets", lambda *args: (None, validation))
    config = {"dataset": id_name, "base_method": "pascl", "data_root": str(tmp_path), "workers": 0,
              "data": {"eval_batch_size": 2}}
    context = DistributedContext(False, 0, 0, 1, torch.device("cpu"))
    lists = tmp_path / "SCOOD" / "data" / "imglist" / f"benchmark_{id_name}"
    lists.mkdir(parents=True)
    for name in data_build.SC_OOD_DATASETS:
        (lists / f"test_{name}.txt").write_text("sample.png {'sc_label': -1}\n", encoding="utf-8")
    bundle = data_build.build_evaluation_data(config, context)
    assert len(bundle.ood) == 6
    assert id_name not in bundle.ood
    (lists / "test_svhn.txt").unlink()
    with pytest.raises(FileNotFoundError, match="test_svhn"):
        data_build.build_evaluation_data(config, context)
