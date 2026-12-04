"""Shared, Streamlit-free metric calculations for model outcomes."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)


def classification_metrics(y_true: Any, y_pred: Any,
                           y_proba: Any | None = None,
                           classes: list[Any] | None = None) -> dict[str, float]:
    """Return shared classification metrics; binary scores use the final class as positive."""
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    class_order = list(classes) if classes is not None else list(pd.unique(actual))
    if not class_order:
        raise ValueError("Classification metrics require at least one class label.")
    binary = len(class_order) == 2
    average = "binary" if binary else "macro"
    metrics = {"accuracy": float(accuracy_score(actual, predicted))}
    if binary:
        actual_positive = actual == class_order[-1]
        predicted_positive = predicted == class_order[-1]
        true_positive = int(np.count_nonzero(actual_positive & predicted_positive))
        false_positive = int(np.count_nonzero(~actual_positive & predicted_positive))
        false_negative = int(np.count_nonzero(actual_positive & ~predicted_positive))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        metrics.update({"precision": float(precision), "recall": float(recall),
                        "f1": float(2 * precision * recall / (precision + recall))
                        if precision + recall else 0.0})
    else:
        options = {"average": average, "labels": class_order, "zero_division": 0}
        metrics.update({"precision": float(precision_score(actual, predicted, **options)),
                        "recall": float(recall_score(actual, predicted, **options)),
                        "f1": float(f1_score(actual, predicted, **options))})
    if y_proba is not None:
        probabilities = np.asarray(y_proba, dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] != len(class_order):
            raise ValueError("Probability columns must match the supplied class order.")
        metrics["log_loss"] = float(log_loss(actual, probabilities, labels=class_order))
        if binary:
            positive = class_order[-1]
            metrics["roc_auc"] = (float(roc_auc_score(actual == positive,
                                                       probabilities[:, -1]))
                                   if pd.Series(actual).nunique() == 2 else float("nan"))
    return metrics


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return the common regression metrics for every evaluated sample."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }
