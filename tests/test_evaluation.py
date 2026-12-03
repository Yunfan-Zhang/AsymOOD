import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import asymood.evaluation as evaluation
from asymood.data import DataBundle
from asymood.distributed import DistributedContext


@pytest.mark.parametrize("method, stages", [("pascl", ["stage2", "stage1"]), ("cocl", ["main"])])
def test_evaluation_checkpoint_routes_and_ood_mean(tmp_path, monkeypatch, method, stages) -> None:
    logits_id = torch.tensor([[6.0, 0.0, 0.0, 0.0, -3.0], [0.0, 6.0, 0.0, 0.0, -3.0]])
    logits_ood = torch.tensor([[0.0, 0.0, 0.0, 0.0, 6.0]])
    validation = DataLoader(TensorDataset(logits_id, torch.tensor([0, 1])), batch_size=2)
    ood = DataLoader(TensorDataset(logits_ood, torch.tensor([-1])), batch_size=1)
    bundle = DataBundle(None, None, validation, [40, 20, 8, 4], {"first": ood, "second": ood})
    monkeypatch.setattr(evaluation, "build_evaluation_data", lambda *args: bundle)
    monkeypatch.setattr(evaluation, "_model", lambda *args: nn.Identity())
    monkeypatch.setattr(evaluation, "load_checkpoint", lambda *args, **kwargs: None)
    selected = []

    def checkpoint(run_dir, stage):
        selected.append(stage)
        return run_dir / stage / "latest.pt"

    monkeypatch.setattr(evaluation, "checkpoint_for_evaluation", checkpoint)
    context = DistributedContext(False, 0, 0, 1, torch.device("cpu"))
    config = {"base_method": method, "dataset": "cifar10", "num_classes": 4, "class_counts": [40, 20, 8, 4]}
    result = evaluation.run_evaluation(config, tmp_path, context)
    assert selected == stages
    assert result["accuracy"]["overall"] == 1.0
    assert result["ood_mean"] == {"auroc": 1.0, "aupr_in": 1.0, "aupr_out": 1.0, "fpr95": 0.0}
    saved = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["ood_mean"] == result["ood_mean"]
