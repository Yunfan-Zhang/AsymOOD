import torch
from torch import nn
import torch.nn.functional as F

import asymood.trainers.pascl as trainer
from asymood.models.pascl import build_pascl_model
from asymood.trainers.pascl import configure_stage2_trainable, pascl_stage1_loss, pascl_stage2_loss


CLASS_COUNTS = [40, 20, 8, 4]


class TinyPASCL(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature_layer = nn.Linear(3 * 8 * 8, 16, bias=False)
        self.norm = nn.BatchNorm1d(16)
        self.classifier = nn.Linear(16, 4)
        self.projection_head = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8))

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.feature_layer(inputs.flatten(start_dim=1))))

    def forward_classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

    def forward_projection(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection_head(features), dim=1)

    def forward(self, inputs: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.forward_features(inputs)
        return features if return_features else self.forward_classifier(features)


def make_config(components: str) -> dict:
    return {
        "dataset": "cifar10",
        "num_classes": 4,
        "components": components,
        "loss": {"ood_weight": 0.5, "contrastive_weight": 0.1, "temperature": 0.07},
        "asymood": {
            "ehno_radius": 0.01,
            "edft_radius": 0.1,
            "edft_steps": 2,
            "edft_step_size": 0.01,
        },
        "stage2": {"logit_tau": 1.0},
    }


def make_batch():
    torch.manual_seed(7)
    views = (torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8))
    labels = torch.tensor([0, 1, 2, 3])
    ood = torch.randn(3, 3, 8, 8)
    return views, labels, ood


def test_pascl_model_has_one_classifier() -> None:
    model = build_pascl_model({"dataset": "cifar10", "num_classes": 10, "projection_dim": 32})
    assert not any("aux" in name for name, _ in model.named_modules())
    features = model.forward_features(torch.randn(2, 3, 32, 32))
    assert model.forward_classifier(features).shape == (2, 10)


def test_pascl_stage1_synthetic_backward() -> None:
    model = TinyPASCL()
    values = pascl_stage1_loss(model, *make_batch(), CLASS_COUNTS, make_config("all"))
    assert all(torch.isfinite(value) for value in values.values())
    values["loss"].backward()
    assert model.feature_layer.weight.grad is not None
    assert model.classifier.weight.grad is not None
    assert model.projection_head[0].weight.grad is not None


def test_pascl_none_is_native(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("a perturbation was called")

    monkeypatch.setattr(trainer, "ehno_loss", forbidden)
    monkeypatch.setattr(trainer, "edft_features", forbidden)
    values = pascl_stage1_loss(TinyPASCL(), *make_batch(), CLASS_COUNTS, make_config("none"))
    assert torch.isfinite(values["loss"])

def test_pascl_stage2_freezes_everything_except_bn_and_classifier() -> None:
    model = TinyPASCL()
    trainable = configure_stage2_trainable(model)
    allowed = {id(parameter) for parameter in model.classifier.parameters()}
    allowed.update(
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
        for parameter in module.parameters(recurse=False)
    )
    assert {id(parameter) for parameter in trainable} == allowed
    values = pascl_stage2_loss(
        model,
        torch.randn(4, 3, 8, 8),
        torch.tensor([0, 1, 2, 3]),
        CLASS_COUNTS,
        make_config("all"),
    )
    values["loss"].backward()
    assert model.classifier.weight.grad is not None
    assert model.norm.weight.grad is not None
    assert model.feature_layer.weight.grad is None
    assert model.projection_head[0].weight.grad is None


def test_pascl_stage2_ehno_ablation_is_native(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("EDFT was called")

    monkeypatch.setattr(trainer, "edft_features", forbidden)
    values = pascl_stage2_loss(
        TinyPASCL(),
        torch.randn(4, 3, 8, 8),
        torch.tensor([0, 1, 2, 3]),
        CLASS_COUNTS,
        make_config("ehno"),
    )
    assert torch.isfinite(values["loss"])
