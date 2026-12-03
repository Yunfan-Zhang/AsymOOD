import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet50


class COCLModel(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int, num_tail_prototypes: int):
        super().__init__()
        if num_tail_prototypes < 1:
            raise ValueError("COCL requires at least one tail prototype")
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.classifier = nn.Linear(feature_dim, num_classes + 1)
        self.tail_prototypes = nn.Parameter(torch.empty(num_tail_prototypes, feature_dim))
        nn.init.uniform_(self.tail_prototypes, -1.0 / math.sqrt(feature_dim), 1.0 / math.sqrt(feature_dim))

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)

    def forward_classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)

    def forward(self, inputs: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.forward_features(inputs)
        return features if return_features else self.forward_classifier(features)

    def tail_prototype_logits(
        self,
        tail_features: torch.Tensor,
        ood_features: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("prototype temperature must be positive")
        def group_normalize(values: torch.Tensor) -> torch.Tensor:
            first, second = torch.chunk(values, 2, dim=1)
            return torch.cat([F.normalize(first, dim=1), F.normalize(second, dim=1)], dim=1)

        tail = group_normalize(tail_features)
        prototypes = group_normalize(self.tail_prototypes)
        ood = group_normalize(ood_features)
        candidates = torch.cat([prototypes, ood], dim=0)
        logits = tail @ candidates.t() / temperature
        return logits - logits.max(dim=1, keepdim=True).values.detach()


def build_cocl_model(config: dict[str, Any]) -> COCLModel:
    dataset = str(config["dataset"])
    num_classes = int(config["num_classes"])
    expected_model = "resnet50" if dataset == "imagenet" else "resnet18"
    if str(config.get("model", expected_model)).lower() != expected_model:
        raise ValueError(f"{dataset} requires {expected_model}")
    if "class_partition" in config:
        num_tail = len(config["class_partition"]["tail"])
    else:
        num_tail = int(config.get("num_tail_classes", round(num_classes * 0.4)))
    if dataset in {"cifar10", "cifar100"}:
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        backbone.maxpool = nn.Identity()
    elif dataset == "imagenet":
        backbone = resnet50(weights=None)
    else:
        raise ValueError(f"unsupported COCL dataset: {dataset}")
    feature_dim = int(backbone.fc.in_features)
    backbone.fc = nn.Identity()
    return COCLModel(backbone, feature_dim, num_classes, num_tail)
