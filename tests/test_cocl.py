import torch
from torch import nn

import asymood.trainers.cocl as trainer
from asymood.models.cocl import COCLModel
from asymood.trainers.cocl import cocl_loss, tail_labels_to_prototype_indices


def make_model() -> COCLModel:
    backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 8), nn.ReLU())
    return COCLModel(backbone, feature_dim=8, num_classes=6, num_tail_prototypes=2)


def make_config(components: str) -> dict:
    return {
        "num_classes": 6,
        "components": components,
        "class_partition": {"head": [0, 3], "medium": [2, 5], "tail": [1, 4]},
        "loss": {
            "ocl_weight": 0.05,
            "prototype_weight": 0.05,
            "debias_weight": 0.1,
            "prototype_temperature": 0.07,
            "debias_margin": 1.0,
        },
        "asymood": {
            "ehno_radius": 0.1,
            "edft_radius": 0.02,
            "edft_steps": 2,
            "edft_step_size": 0.01,
        },
    }


def make_batch():
    torch.manual_seed(8)
    id_inputs = torch.randn(6, 3, 4, 4)
    labels = torch.tensor([0, 1, 2, 3, 4, 1])
    ood_inputs = torch.randn(4, 3, 4, 4)
    return id_inputs, labels, ood_inputs


def test_noncontiguous_tail_label_mapping() -> None:
    labels = torch.tensor([4, 1, 4, 1])
    result = tail_labels_to_prototype_indices(labels, torch.tensor([1, 4]), 6)
    assert result.tolist() == [1, 0, 1, 0]


def test_cocl_synthetic_batch_forward_backward() -> None:
    model = make_model()
    values = cocl_loss(model, *make_batch(), make_config("all"))
    assert torch.isfinite(values["loss"])
    values["loss"].backward()
    assert model.classifier.weight.grad is not None
    assert model.tail_prototypes.grad is not None
    assert next(model.backbone.parameters()).grad is not None


def test_components_none_uses_native_loss_only(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("a perturbation was called")

    monkeypatch.setattr(trainer, "ehno_loss", forbidden)
    monkeypatch.setattr(trainer, "edft_features", forbidden)
    values = cocl_loss(make_model(), *make_batch(), make_config("none"))
    assert torch.isfinite(values["loss"])
