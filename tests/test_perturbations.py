import torch
import torch.nn.functional as F
from torch import nn

from asymood.perturbations import edft_features, ehno_loss, select_head_near


def test_ehno_selection_uses_only_first_k_logits() -> None:
    logits = torch.tensor([[2.0, 1.0, 100.0], [0.0, 3.0, 200.0]])
    selected = select_head_near(logits, num_id_classes=2, head_classes=[0])
    assert selected.tolist() == [True, False]


def test_ehno_rejects_non_id_or_duplicate_head_classes() -> None:
    logits = torch.randn(2, 3)
    for head_classes in ([2], [-1], [0, 0]):
        try:
            select_head_near(logits, num_id_classes=2, head_classes=head_classes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid head classes were accepted: {head_classes}")


def test_ehno_temperature_changes_ascent_direction() -> None:
    classifier = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    features = torch.tensor([[1.0, 0.2]])
    low = ehno_loss(features, classifier, lambda logits: -logits.mean(), 3, [0, 1], 0.5, temperature=0.1)
    high = ehno_loss(features, classifier, lambda logits: -logits.mean(), 3, [0, 1], 0.5, temperature=10.0)
    low_delta = low.perturbed_features - features
    high_delta = high.perturbed_features - features
    assert not torch.allclose(low_delta, high_delta, atol=1e-3)


def test_ehno_preserves_targets_radius_weighting_and_outer_gradient() -> None:
    classifier = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    features = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.2]], requires_grad=True)
    targets = torch.tensor([2, 2, 2])
    seen_targets: list[torch.Tensor] = []

    def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        seen_targets.append(labels.detach().clone())
        return F.cross_entropy(logits, labels)

    result = ehno_loss(features, classifier, loss_fn, 2, [0], 0.25, targets)
    assert result.selected_mask.tolist() == [True, False, True]
    assert torch.equal(seen_targets[0], targets)
    assert torch.equal(seen_targets[1], targets[result.selected_mask])
    delta = result.perturbed_features - features[result.selected_mask]
    assert torch.allclose(delta.norm(dim=1), torch.full((2,), 0.25), atol=1e-6)
    expected = 3.0 / 5.0 * result.clean_loss + 2.0 / 5.0 * result.hard_loss
    assert torch.allclose(result.loss, expected)
    result.loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert classifier.weight.grad is not None and torch.isfinite(classifier.weight.grad).all()


def test_ehno_empty_selection_is_exact_fallback() -> None:
    classifier = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    features = torch.tensor([[2.0, 0.0], [1.0, 0.0]], requires_grad=True)
    expected = F.cross_entropy(classifier(features), torch.tensor([1, 1]))
    result = ehno_loss(features, classifier, F.cross_entropy, 2, [1], 0.1, torch.tensor([1, 1]))
    assert not result.selected_mask.any()
    assert result.hard_loss is None
    assert torch.equal(result.loss, expected)


def test_edft_zero_start_tail_only_projection_steps_and_outer_gradient() -> None:
    classifier = nn.Linear(3, 3, bias=False)
    features = torch.randn(4, 3, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 1])
    candidates: list[torch.Tensor] = []

    def objective(candidate: torch.Tensor) -> torch.Tensor:
        candidates.append(candidate.detach().clone())
        return F.cross_entropy(classifier(candidate), labels)

    result = edft_features(features, labels, [1], objective, radius=0.05, steps=10, step_size=0.01)
    assert result.steps == 10
    assert len(candidates) == 10
    assert torch.equal(candidates[0], features.detach())
    assert torch.equal(result.delta[labels != 1], torch.zeros_like(result.delta[labels != 1]))
    assert torch.all(result.delta.flatten(1).norm(dim=1) <= 0.050001)
    outer = F.cross_entropy(classifier(result.features), labels)
    outer.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert classifier.weight.grad is not None and torch.isfinite(classifier.weight.grad).all()


def test_edft_zero_radius_is_identity() -> None:
    features = torch.randn(3, 4, requires_grad=True)
    labels = torch.tensor([0, 1, 2])
    result = edft_features(features, labels, [2], lambda value: value.square().mean(), radius=0.0)
    assert result.steps == 0
    assert result.features is features
    assert torch.equal(result.delta, torch.zeros_like(features))
