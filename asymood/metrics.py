from collections.abc import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .partitions import ClassPartition


def ood_metrics(id_scores: Iterable[float], ood_scores: Iterable[float]) -> dict[str, float]:
    """Compute OOD metrics from scores where larger means more OOD-like.

    FPR@95 is the OOD acceptance rate at the first empirical threshold
    accepting at least 95% of ID samples. Ties are kept together.
    """
    id_values = np.asarray(list(id_scores), dtype=np.float64)
    ood_values = np.asarray(list(ood_scores), dtype=np.float64)
    if id_values.size == 0 or ood_values.size == 0:
        raise ValueError("both ID and OOD scores must be non-empty")
    if id_values.ndim != 1 or ood_values.ndim != 1:
        raise ValueError("ID and OOD scores must be one-dimensional")
    if not np.isfinite(id_values).all() or not np.isfinite(ood_values).all():
        raise ValueError("ID and OOD scores must be finite")

    labels_out = np.concatenate([np.zeros(id_values.size), np.ones(ood_values.size)])
    scores_out = np.concatenate([id_values, ood_values])
    labels_in = 1.0 - labels_out
    scores_in = -scores_out
    fpr, tpr, _ = roc_curve(labels_in, scores_in, drop_intermediate=False)
    index = int(np.flatnonzero(tpr >= 0.95)[0])
    return {
        "auroc": float(roc_auc_score(labels_out, scores_out)),
        "aupr_in": float(average_precision_score(labels_in, scores_in)),
        "aupr_out": float(average_precision_score(labels_out, scores_out)),
        "fpr95": float(fpr[index]),
    }


def split_sc_ood_scores(
    id_scores: Iterable[float],
    benchmark_scores: Iterable[float],
    semantic_labels: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    id_values = np.asarray(list(id_scores), dtype=np.float64)
    scores = np.asarray(list(benchmark_scores), dtype=np.float64)
    labels = np.asarray(list(semantic_labels), dtype=np.int64)
    if scores.shape != labels.shape:
        raise ValueError("benchmark scores and semantic labels must have the same shape")
    semantic_id = scores[labels >= 0]
    real_ood = scores[labels < 0]
    return np.concatenate([id_values, semantic_id]), real_ood


def grouped_accuracy(
    predictions: Iterable[int],
    targets: Iterable[int],
    partition: ClassPartition,
) -> dict[str, float]:
    pred = np.asarray(list(predictions), dtype=np.int64)
    target = np.asarray(list(targets), dtype=np.int64)
    if pred.shape != target.shape or pred.size == 0:
        raise ValueError("predictions and targets must have the same non-empty shape")

    result = {"overall": float(np.mean(pred == target))}
    for name in ("head", "medium", "tail"):
        class_accuracies = []
        for class_index in getattr(partition, name):
            mask = target == class_index
            if mask.any():
                class_accuracies.append(np.mean(pred[mask] == target[mask]))
        result[name] = float(np.mean(class_accuracies)) if class_accuracies else float("nan")
    return result
