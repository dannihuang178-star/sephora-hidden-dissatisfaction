from __future__ import annotations

from typing import Iterable

import pandas as pd

from .classifier import DIMENSIONS


def _safe_divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def binary_metrics(
    actual: Iterable[int], predicted: Iterable[int]
) -> dict[str, int | float | bool | None]:
    pairs = list(zip(map(int, actual), map(int, predicted), strict=True))
    tp = sum(a == 1 and p == 1 for a, p in pairs)
    fp = sum(a == 0 and p == 1 for a, p in pairs)
    fn = sum(a == 1 and p == 0 for a, p in pairs)
    tn = sum(a == 0 and p == 0 for a, p in pairs)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall
        else None
    )
    support = tp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_support": support,
        "predicted_positive": tp + fp,
        "exploratory": support < 10,
    }


def evaluate_frame(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    *,
    dataset_role: str,
) -> dict[str, object]:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same row count")
    dimension_columns = [f"{dimension}_flag" for dimension in DIMENSIONS]
    target = binary_metrics(
        actual["manual_label"], predicted["complaint_target_flag"]
    )
    dimensions = {
        dimension: binary_metrics(
            actual[f"{dimension}_flag"], predicted[f"{dimension}_flag"]
        )
        for dimension in DIMENSIONS
    }
    actual_matrix = actual[dimension_columns].astype(int)
    predicted_matrix = predicted[dimension_columns].astype(int)
    exact_match = (actual_matrix == predicted_matrix).all(axis=1)
    hamming = (actual_matrix != predicted_matrix).to_numpy().mean()
    return {
        "dataset_role": dataset_role,
        "independent_validation": dataset_role == "holdout",
        "row_count": len(actual),
        "complaint_target": target,
        "dimensions": dimensions,
        "exact_match_rate": float(exact_match.mean()),
        "hamming_loss": float(hamming),
    }
