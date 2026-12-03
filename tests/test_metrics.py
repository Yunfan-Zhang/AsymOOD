import numpy as np
import pytest

from asymood.metrics import grouped_accuracy, ood_metrics, split_sc_ood_scores
from asymood.partitions import ClassPartition


def test_perfect_ood_metrics() -> None:
    values = ood_metrics([-1.0, -0.5, -0.2], [0.2, 0.5, 1.0])
    assert values == {"auroc": 1.0, "aupr_in": 1.0, "aupr_out": 1.0, "fpr95": 0.0}


def test_fpr95_uses_id_recall_not_ood_recall() -> None:
    values = ood_metrics(np.arange(20) / 20, [0.1, 0.2, 0.93, 0.97])
    # Accept ID scores <= 0.90: 19/20 ID and 2/4 OOD samples.
    assert values["fpr95"] == 0.5


def test_fpr95_keeps_tied_scores_together() -> None:
    assert ood_metrics([0.0] * 19 + [1.0], [0.5, 0.8])["fpr95"] == 0.0
    assert ood_metrics([0.0] * 20, [0.0, 0.5])["fpr95"] == 0.5


@pytest.mark.parametrize("id_scores, ood_scores", [([], [1]), ([0], []), ([float("nan")], [1]), ([[0]], [1])])
def test_invalid_metric_inputs_fail(id_scores, ood_scores) -> None:
    with pytest.raises(ValueError):
        ood_metrics(id_scores, ood_scores)


def test_sc_ood_semantic_id_is_moved_to_id_scores() -> None:
    id_scores, ood_scores = split_sc_ood_scores([-1.0], [0.1, 0.8, -0.7], [-1, -1, 4])
    assert np.array_equal(id_scores, np.array([-1.0, -0.7]))
    assert np.array_equal(ood_scores, np.array([0.1, 0.8]))


def test_grouped_accuracy() -> None:
    partition = ClassPartition(head=(0, 1), medium=(2,), tail=(3,))
    values = grouped_accuracy([0, 0, 2, 1], [0, 1, 2, 3], partition)
    assert values["overall"] == 0.5
    assert values["head"] == 0.5
    assert values["medium"] == 1.0
    assert values["tail"] == 0.0


def test_group_accuracy_is_class_balanced() -> None:
    partition = ClassPartition(head=(0, 1), medium=(2,), tail=(3,))
    values = grouped_accuracy([0, 0, 0, 0], [0, 0, 0, 1], partition)
    assert values["overall"] == 0.75
    assert values["head"] == 0.5
