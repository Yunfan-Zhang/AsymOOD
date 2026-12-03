import torch

from asymood.models import build_cocl_model, build_pascl_model


def test_imagenet_models_build_and_forward_on_cpu() -> None:
    inputs = torch.randn(1, 3, 64, 64)

    pascl = build_pascl_model({"dataset": "imagenet", "num_classes": 1000})
    pascl.eval()
    with torch.no_grad():
        features = pascl.forward_features(inputs)
        logits = pascl.forward_classifier(features)
    assert features.shape == (1, 2048)
    assert logits.shape == (1, 1000)
    assert next(pascl.parameters()).device.type == "cpu"

    cocl = build_cocl_model(
        {
            "dataset": "imagenet",
            "num_classes": 1000,
            "class_partition": {"head": [0], "medium": [1], "tail": [2, 3]},
        }
    )
    cocl.eval()
    with torch.no_grad():
        features = cocl.forward_features(inputs)
        logits = cocl.forward_classifier(features)
    assert features.shape == (1, 2048)
    assert logits.shape == (1, 1001)
    assert cocl.tail_prototypes.shape == (2, 2048)
