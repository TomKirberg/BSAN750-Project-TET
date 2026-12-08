"""Pure k-nearest-neighbors fitting and diagnostics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics import classification_metrics, regression_metrics


@dataclass
class KNNOutcome:
    estimator: Any
    metrics: dict[str, dict[str, float]]
    predictions: dict[str, pd.DataFrame]
    k_curve: pd.DataFrame
    notes: list[str]


def fit_knn(split: dict[str, Any], problem_type: str, target: str,
            features: list[str], k: int = 5, metric: str = "euclidean",
            weights: str = "uniform", standardize: bool = True,
            positive_class: Any | None = None) -> KNNOutcome:
    """Fit a KNN model and calculate split metrics and k diagnostics."""
    if problem_type not in {"classification", "regression"}:
        raise ValueError("k-NN supports classification and regression problems.")
    x_train, y_train = _frame(split.get("X_train"), features), _series(split.get("y_train"), target)
    if not features or x_train.empty or len(x_train) != len(y_train):
        raise ValueError("The training split is empty or inconsistent. Recreate it in step 4.")
    if x_train.isna().any().any() or y_train.isna().any():
        raise ValueError("The training split contains missing values. Clean the data in step 2 and recreate it.")
    if metric not in {"euclidean", "manhattan"} or weights not in {"uniform", "distance"}:
        raise ValueError("Choose Euclidean or Manhattan distance and uniform or distance weights.")
    if not 1 <= k <= len(x_train):
        raise ValueError(f"Choose k between 1 and the {len(x_train)} training rows.")
    estimator_class = KNeighborsClassifier if problem_type == "classification" else KNeighborsRegressor

    def build(neighbors: int):
        model = estimator_class(n_neighbors=neighbors, metric=metric, weights=weights)
        return make_pipeline(StandardScaler(), model) if standardize else model

    estimator = build(k).fit(x_train, y_train)
    predictions: dict[str, pd.DataFrame] = {}
    metrics: dict[str, dict[str, float]] = {name: {} for name in ("train", "validation", "test")}
    for sample in metrics:
        xx, yy = split.get(f"X_{sample}"), split.get(f"y_{sample}")
        if xx is None or yy is None or len(yy) == 0:
            continue
        truth = _series(yy, target)
        x_part = _frame(xx, features)
        if sample == "train":
            predicted, raw_probabilities, model_classes = _training_predictions_without_self(
                estimator, x_train, y_train, k, problem_type, positive_class
            )
        else:
            predicted = estimator.predict(x_part)
            model_classes = (list(estimator[-1].classes_) if hasattr(estimator, "steps")
                             else list(estimator.classes_)) if problem_type == "classification" else []
            raw_probabilities = estimator.predict_proba(x_part) if problem_type == "classification" else None
        if problem_type == "classification":
            classes = model_classes
            if len(classes) == 2:
                positive = classes[-1] if positive_class is None else positive_class
                if positive not in classes:
                    raise ValueError("The selected positive class is not present in the training split.")
                classes = [value for value in model_classes if value != positive] + [positive]
            elif positive_class is not None:
                raise ValueError("Choose a positive class only for a binary classification problem.")
            probabilities = raw_probabilities[:, [model_classes.index(value) for value in classes]]
            metrics[sample] = classification_metrics(truth, predicted, probabilities, classes)
        else:
            metrics[sample] = regression_metrics(truth, predicted)
        predictions[sample] = pd.DataFrame({"actual": truth.to_numpy(), "predicted": predicted}, index=truth.index)
        if problem_type == "regression":
            predictions[sample]["residual"] = truth.to_numpy() - predicted
    max_k = min(30, len(x_train))
    validation_x, validation_y = split.get("X_validation"), split.get("y_validation")
    rows = []
    if validation_x is not None and validation_y is not None and len(validation_y):
        for neighbors in range(1, max_k + 1):
            candidate = build(neighbors).fit(x_train, y_train)
            pred = candidate.predict(_frame(validation_x, features))
            if problem_type == "classification":
                score = float(np.mean(np.asarray(validation_y) == pred))
            else:
                score = float(np.sqrt(np.mean((np.asarray(validation_y, dtype=float)
                                               - np.asarray(pred, dtype=float)) ** 2)))
            rows.append({"k": neighbors, "score": float(score), "sample": "validation"})
    else:
        folds = min(5, max(2, len(x_train) // 2))
        max_cv_neighbors = min(max_k, len(x_train) - int(np.ceil(len(x_train) / folds)))
        for neighbors in range(1, max_cv_neighbors + 1):
            scores = cross_val_score(build(neighbors), x_train, y_train, cv=folds,
                                     scoring="accuracy" if problem_type == "classification" else "neg_root_mean_squared_error")
            score = float(np.mean(scores))
            rows.append({"k": neighbors, "score": score if problem_type == "classification" else -score,
                         "sample": "cross-validation"})
    notes = ["Feature scaling is fitted on training data only. Small k can overfit noise; large k can underfit local structure.",
             "Training metrics use neighbors other than the observation itself to avoid an optimistic self-match score."]
    if problem_type == "classification" and max(y_train.value_counts(normalize=True)) > 0.8:
        notes.append("Warning: the training classes are imbalanced; consider macro F1 alongside accuracy.")
    return KNNOutcome(estimator, metrics, predictions, pd.DataFrame(rows), notes)


def _training_predictions_without_self(estimator: Any, x_train: pd.DataFrame,
                                      y_train: pd.Series,
                                      k: int, problem_type: str,
                                      positive_class: Any | None
                                      ) -> tuple[np.ndarray, np.ndarray | None, list[Any]]:
    """Predict training rows using k nearest other rows, excluding each row itself."""
    neighbor_model = estimator[-1] if hasattr(estimator, "steps") else estimator
    neighbor_count = min(k, len(y_train) - 1)
    if neighbor_count < 1:
        predicted = estimator.predict(x_train)
        if problem_type == "classification":
            classes = list(neighbor_model.classes_)
            probabilities = estimator.predict_proba(x_train)
            return predicted, probabilities, classes
        return predicted, None, []
    distances, indices = neighbor_model.kneighbors(n_neighbors=neighbor_count)
    if problem_type == "classification":
        classes = list(neighbor_model.classes_)
        neighbor_labels = np.asarray(y_train)[indices]
        weights = _neighbor_weights(distances, neighbor_model.weights)
        probabilities = np.column_stack([
            (weights * (neighbor_labels == class_name)).sum(axis=1)
            for class_name in classes
        ])
        totals = probabilities.sum(axis=1, keepdims=True)
        probabilities = np.divide(probabilities, totals, out=np.zeros_like(probabilities),
                                  where=totals != 0)
        predicted = np.asarray(classes, dtype=object)[np.argmax(probabilities, axis=1)]
        if len(classes) == 2 and positive_class is not None and positive_class not in classes:
            raise ValueError("The selected positive class is not present in the training split.")
        return predicted, probabilities, classes
    neighbor_targets = np.asarray(y_train, dtype=float)[indices]
    weights = _neighbor_weights(distances, neighbor_model.weights)
    totals = weights.sum(axis=1, keepdims=True)
    predicted = (neighbor_targets * weights).sum(axis=1) / totals[:, 0]
    return predicted, None, []

def _neighbor_weights(distances: np.ndarray, weighting: Any) -> np.ndarray:
    """Apply k-NN uniform or distance weights, including exact duplicate points."""
    if weighting != "distance":
        return np.ones_like(distances, dtype=float)
    zero_distances = distances == 0
    has_zero = zero_distances.any(axis=1, keepdims=True)
    inverse = np.divide(1.0, distances, out=np.zeros_like(distances, dtype=float),
                        where=~zero_distances)
    return np.where(has_zero, zero_distances.astype(float), inverse)


def _frame(value: Any, columns: list[str]) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.loc[:, columns].copy()
    return pd.DataFrame(value, columns=columns)


def _series(value: Any, name: str) -> pd.Series:
    return value.copy().rename(name) if isinstance(value, pd.Series) else pd.Series(value, name=name)
