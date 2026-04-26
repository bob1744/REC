from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def safe_roc_auc(y_true: list[float], y_score: list[float]) -> float:
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_group_auc(y_true: list[float], y_score: list[float], group_ids: list[Any]) -> tuple[float, int]:
    grouped: dict[Any, tuple[list[float], list[float]]] = {}
    for label, score, group_id in zip(y_true, y_score, group_ids):
        labels, scores = grouped.setdefault(group_id, ([], []))
        labels.append(label)
        scores.append(score)

    auc_values: list[float] = []
    for labels, scores in grouped.values():
        if len(set(labels)) < 2:
            continue
        auc_values.append(safe_roc_auc(labels, scores))
    if not auc_values:
        return float("nan"), 0
    return float(np.mean(auc_values)), len(auc_values)


def summarize_classification_metrics(
    loss: float,
    y_true: list[float],
    y_score: list[float],
    group_ids: list[Any] | None = None,
    compute_uauc: bool = False,
) -> dict[str, Any]:
    metrics = {
        "loss": float(loss),
        "auc": safe_roc_auc(y_true, y_score),
        "num_samples": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)) if y_true else float("nan"),
    }
    if compute_uauc and group_ids is not None:
        uauc, valid_groups = safe_group_auc(y_true, y_score, group_ids)
        metrics["uauc"] = uauc
        metrics["uauc_valid_groups"] = valid_groups
    return metrics
