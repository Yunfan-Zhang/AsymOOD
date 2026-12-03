from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

import asymood.runner as runner
from asymood.data import DataBundle
from asymood.distributed import DistributedContext
from asymood.manifest import read_manifest


class ViewDataset(Dataset):
    def __init__(self) -> None:
        self.images = torch.randn(10, 3, 4, 4)
        self.labels = torch.arange(10)

    def __len__(self) -> int:
        return 10

    def __getitem__(self, index: int):
        image = self.images[index]
        return (image, image + 0.01), self.labels[index]


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(48, 12), nn.BatchNorm1d(12), nn.ReLU())
        self.classifier = nn.Linear(12, 10)
        self.projection_head = nn.Linear(12, 6)

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)

    def forward_classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

    def forward_projection(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection_head(features), dim=1)

    def forward(self, inputs: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.forward_features(inputs)
        return features if return_features else self.forward_classifier(features)


def make_config(tmp_path: Path) -> dict:
    return {
        "base_method": "pascl",
        "dataset": "cifar10",
        "num_classes": 10,
        "components": "none",
        "data_root": str(tmp_path),
        "output_root": str(tmp_path),
        "device": "cpu",
        "workers": 0,
        "seed": 1,
        "data": {"train_batch_size": 10, "ood_batch_size": 4, "eval_batch_size": 10},
        "training": {
            "epochs": 1,
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "scheduler": "cosine",
        },
        "stage2": {
            "epochs": 1,
            "batch_size": 10,
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "logit_tau": 1.0,
        },
        "loss": {"ood_weight": 0.5, "contrastive_weight": 0.1, "temperature": 0.07},
        "asymood": {"ehno_radius": 0.01, "edft_radius": 0.1, "edft_steps": 10, "edft_step_size": 0.01},
    }


def test_pascl_two_stage_manifest_and_checkpoints(tmp_path: Path, monkeypatch) -> None:
    counts = list(range(10, 0, -1))
    validation = DataLoader(TensorDataset(torch.randn(10, 3, 4, 4), torch.arange(10)), batch_size=10)
    auxiliary = DataLoader(TensorDataset(torch.randn(4, 3, 4, 4), torch.full((4,), -1)), batch_size=4)
    stage1 = DataBundle(DataLoader(ViewDataset(), batch_size=10), auxiliary, validation, counts, {})
    stage2 = DataBundle(
        DataLoader(TensorDataset(torch.randn(10, 3, 4, 4), torch.arange(10)), batch_size=10),
        None,
        validation,
        counts,
        {},
    )
    monkeypatch.setattr(runner, "build_training_data", lambda config, context, stage: stage1 if stage == "stage1" else stage2)
    monkeypatch.setattr(runner, "_new_model", lambda config: TinyModel())
    run_dir = tmp_path / "runs" / "pascl" / "cifar10" / "short-run"
    context = DistributedContext(False, 0, 0, 1, torch.device("cpu"))
    runner.run_training(make_config(tmp_path), run_dir, context, resume=False)
    manifest = read_manifest(run_dir)
    assert manifest["stages"]["stage1"]["status"] == "completed"
    assert manifest["stages"]["stage2"]["status"] == "completed"
    assert (run_dir / "stage1" / "best.pt").is_file()
    assert (run_dir / "stage2" / "best.pt").is_file()
    assert len(str(run_dir)) < 200
    stage1_lines = (run_dir / "stage1" / "metrics.jsonl").read_text(encoding="utf-8")
    stage2_lines = (run_dir / "stage2" / "metrics.jsonl").read_text(encoding="utf-8")
    runner.run_training(make_config(tmp_path), run_dir, context, resume=True)
    assert (run_dir / "stage1" / "metrics.jsonl").read_text(encoding="utf-8") == stage1_lines
    assert (run_dir / "stage2" / "metrics.jsonl").read_text(encoding="utf-8") == stage2_lines
    saved_config = (run_dir / "config.yaml").read_bytes()
    changed = make_config(tmp_path)
    changed["training"]["learning_rate"] = 0.5
    with pytest.raises(ValueError, match="resume configuration"):
        runner.run_training(changed, run_dir, context, resume=True)
    assert (run_dir / "config.yaml").read_bytes() == saved_config


def test_distributed_validation_uses_unwrapped_model(monkeypatch) -> None:
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.module = nn.BatchNorm1d(2)

        def forward(self, *args):
            raise AssertionError("validation must not trigger per-batch DDP collectives")

    model = Wrapper()
    broadcasts = []
    reductions = []
    monkeypatch.setattr(runner.dist, "broadcast", lambda tensor, src: broadcasts.append(tensor))
    monkeypatch.setattr(runner.dist, "all_reduce", lambda tensor, op: reductions.append(tensor.clone()))
    validation = DataLoader(TensorDataset(torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]]),
                                         torch.tensor([0, 1, 0])), batch_size=2)
    bundle = DataBundle(None, None, validation, [2, 1], {})
    context = DistributedContext(True, 0, 0, 2, torch.device("cpu"))
    assert runner._validation_accuracy(model, bundle, {"num_classes": 2}, context) == 1.0
    assert len(broadcasts) == len(list(model.module.buffers()))
    assert len(reductions) == 1
