from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet50


class PASCLModel(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int, projection_dim: int = 128):
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.classifier = nn.Linear(feature_dim, num_classes)
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim),
        )

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)

    def forward_classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

    def forward_projection(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection_head(features), dim=1)

    def forward(self, inputs: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.forward_features(inputs)
        return features if return_features else self.forward_classifier(features)


def build_pascl_model(config: dict[str, Any]) -> PASCLModel:
    dataset = str(config["dataset"])
    num_classes = int(config["num_classes"])
    projection_dim = int(config.get("projection_dim", 128))
    expected_model = "resnet50" if dataset == "imagenet" else "resnet18"
    if str(config.get("model", expected_model)).lower() != expected_model:
        raise ValueError(f"{dataset} requires {expected_model}")
    if dataset in {"cifar10", "cifar100"}:
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        backbone.maxpool = nn.Identity()
    elif dataset == "imagenet":
        backbone = resnet50(weights=None)
    else:
        raise ValueError(f"unsupported PASCL dataset: {dataset}")
    feature_dim = int(backbone.fc.in_features)
    backbone.fc = nn.Identity()
    return PASCLModel(backbone, feature_dim, num_classes, projection_dim)
