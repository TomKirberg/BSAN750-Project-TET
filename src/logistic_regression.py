"""Pure logistic regression fitting and evaluation helpers."""

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics import classification_metrics


@dataclass
class LogisticOutcome:
    model: Any
    estimator: Any
    binary: bool
    classes: list[Any]
    coefficients: pd.DataFrame
    summary: dict[str, Any]
    metrics: dict[str, dict[str, float]]
    predictions: dict[str, pd.DataFrame]
    notes: list[str]
    fallback: bool


def fit_logistic(split: dict[str, Any], target: str, features: list[str],
                 positive_class: Any | None = None, cutoff: float = 0.5,
                 false_positive_cost: float | None = None,
                 false_negative_cost: float | None = None) -> LogisticOutcome:
    """Fit binary statsmodels or scaled multinomial logistic regression."""
    x_train = _frame(split.get("X_train"), features)
    y_train = _series(split.get("y_train"), target)
    if x_train.empty or not features or len(x_train) != len(y_train):
        raise ValueError("The training split is empty or inconsistent. Recreate it in step 4.")
    if x_train.isna().any().any() or y_train.isna().any():
        raise ValueError("The training split has missing values. Clean the data in step 3 and recreate the split.")
    classes = list(pd.unique(y_train))
    if len(classes) < 2:
        raise ValueError("The training split needs at least two classes. Recreate the split in step 4.")
    selected_positive = positive_class
    if len(classes) == 2:
        classes = sorted(classes)
        positive = classes[-1] if positive_class is None else positive_class
        if positive not in classes:
            raise ValueError("The selected positive class is not present in the training split.")
        selected_positive = positive
        outcome = _fit_binary(x_train, y_train, positive, cutoff)
    else:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
        estimator.fit(x_train, y_train)
        model = estimator[-1]
        coefficient_rows = []
        for class_name, values in zip(model.classes_, model.coef_):
            coefficient_rows.extend({"Class": class_name, "Feature": feature,
                                     "Coefficient": float(value)}
                                    for feature, value in zip(features, values))
        coefficient_rows.extend({"Class": class_name, "Feature": "Intercept",
                                 "Coefficient": float(value)}
                                for class_name, value in zip(model.classes_, model.intercept_))
        classes = list(model.classes_)
        predictions, metrics = _evaluate_splits(split, estimator, target, classes, None, cutoff)
        notes = ["Multiclass coefficients describe changes in class log-odds; features were standardized using training data only."]
        if max(y_train.value_counts(normalize=True)) > 0.8:
            notes.append("Warning: the training classes are imbalanced; accuracy alone may hide weak minority-class performance.")
        outcome = LogisticOutcome(model, estimator, False, list(model.classes_),
                                  pd.DataFrame(coefficient_rows),
                                  {"converged": True, "fit": "scikit-learn multinomial",
                                   "n": len(y_train), "classes": len(model.classes_)},
                                  metrics, predictions, notes, False)
    if outcome.binary:
        outcome.predictions, outcome.metrics = _evaluate_splits(
            split, outcome.estimator, target, outcome.classes,
            selected_positive, cutoff)
        outcome.notes = _binary_notes(outcome.coefficients, outcome.metrics,
                                      outcome.classes, selected_positive)
        if max(y_train.value_counts(normalize=True)) > 0.8:
            outcome.notes.append("Warning: the training classes are imbalanced; accuracy alone may hide weak minority-class performance.")
        if false_positive_cost is not None and false_negative_cost is not None:
            outcome.notes.append("Cost-based threshold settings are available; review the false-positive and false-negative trade-off before use.")
    return outcome


def _fit_binary(x: pd.DataFrame, y: pd.Series, positive: Any,
                cutoff: float) -> LogisticOutcome:
    if not 0.01 <= cutoff <= 0.99:
        raise ValueError("Choose a probability cutoff between 0.01 and 0.99.")
    encoded = (y == positive).astype(int)
    design = sm.add_constant(x.astype(float), has_constant="add")
    fallback = False
    model = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            candidate = sm.Logit(encoded, design).fit(disp=False, maxiter=200)
        if not candidate.mle_retvals.get("converged", True) or caught:
            raise RuntimeError("The statsmodels fit did not converge reliably.")
        model = candidate
        params = model.params
        intervals = model.conf_int()
        table = pd.DataFrame({"Coefficient": params, "Odds ratio": np.exp(params),
                              "CI lower": np.exp(intervals.iloc[:, 0]),
                              "CI upper": np.exp(intervals.iloc[:, 1]),
                              "p-value": model.pvalues})
        ordered_classes = [value for value in pd.unique(y) if value != positive] + [positive]
        estimator = _BinaryStatsmodelsAdapter(model, list(x.columns), ordered_classes)
        summary = {"converged": True, "fit": "statsmodels Logit",
                   "n": int(model.nobs),
                   "pseudo_r_squared": float(1 - model.llf / model.llnull),
                   "log_likelihood": float(model.llf), "aic": float(model.aic)}
    except Exception:
        fallback = True
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
        estimator.fit(x, y)
        fitted = estimator[-1]
        positive_index = list(fitted.classes_).index(positive)
        if fitted.coef_.shape[0] == 1:
            direction = 1 if positive_index == 1 else -1
            coef = fitted.coef_[0] * direction
            intercept = float(fitted.intercept_[0] * direction)
        else:
            coef = fitted.coef_[positive_index]
            intercept = float(fitted.intercept_[positive_index])
        table = pd.DataFrame({"Feature": list(x.columns), "Coefficient": coef,
                              "Odds ratio": np.exp(coef)})
        table.loc[len(table)] = {"Feature": "Intercept", "Coefficient": intercept,
                                 "Odds ratio": float(np.exp(intercept))}
        summary = {"converged": True, "fit": "regularized scikit-learn fallback",
                   "n": len(y), "classes": len(fitted.classes_)}
    notes = []
    if fallback:
        notes.append("Warning: the unregularized fit had separation or convergence problems; a regularized scikit-learn model was used instead.")
    ordered_classes = [value for value in pd.unique(y) if value != positive] + [positive]
    return LogisticOutcome(model if model is not None else estimator, estimator, True,
                           ordered_classes, table, summary, {}, {}, notes, fallback)


class _BinaryStatsmodelsAdapter:
    """Expose statsmodels probabilities through a predict_proba interface."""
    def __init__(self, model: Any, features: list[str], classes: list[Any]):
        self.model = model
        self.features = features
        self.classes = classes

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        probability = np.asarray(self.model.predict(
            sm.add_constant(frame[self.features].astype(float), has_constant="add")))
        return np.column_stack((1 - probability, probability))


def _evaluate_splits(split: dict[str, Any], estimator: Any, target: str,
                     classes: list[Any], positive: Any | None,
                     cutoff: float) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, float]]]:
    predictions: dict[str, pd.DataFrame] = {}
    metrics: dict[str, dict[str, float]] = {name: {} for name in ("train", "validation", "test")}
    for sample in metrics:
        x_values, y_values = split.get(f"X_{sample}"), split.get(f"y_{sample}")
        if x_values is None or y_values is None or len(y_values) == 0:
            continue
        x_part = _frame(x_values, list(x_values.columns) if isinstance(x_values, pd.DataFrame) else [])
        truth = _series(y_values, target)
        probabilities = estimator.predict_proba(x_part)
        if hasattr(estimator, "steps"):
            model_classes = list(estimator[-1].classes_)
        else:
            model_classes = list(estimator.classes)
        if len(model_classes) == len(classes):
            probabilities = probabilities[:, [model_classes.index(label) for label in classes]]
        if positive is not None:
            positive_probability = probabilities[:, -1]
            predicted = np.where(positive_probability >= cutoff, positive, classes[0])
        else:
            positive_probability = None
            predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
        metrics[sample] = classification_metrics(truth, predicted, probabilities, classes)
        predictions[sample] = pd.DataFrame({"actual": truth.to_numpy(), "predicted": predicted,
                                            **({"positive_probability": positive_probability} if positive_probability is not None else {})},
                                           index=truth.index)
    return predictions, metrics


def _binary_notes(coefficients: pd.DataFrame, metrics: dict[str, dict[str, float]],
                  classes: list[Any], positive: Any) -> list[str]:
    notes = [f"An odds ratio describes the change in odds for a one-unit increase in a feature, holding the other features constant. The modeled positive class is {positive}."]
    if "p-value" in coefficients:
        sig = [str(name) for name, row in coefficients.iterrows()
               if str(name) != "const" and row["p-value"] < 0.05]
        notes.append(f"Statistically significant predictors at the 0.05 level: {', '.join(sig)}." if sig else "No predictors are statistically significant at the 0.05 level.")
    if len(classes) == 2:
        notes.append(f"The outcome has two classes: {classes[0]} and {classes[1]}.")
    if max(metrics.get("train", {}).get("accuracy", 0), 0) - metrics.get("test", {}).get("accuracy", 0) > 0.15:
        notes.append("Warning: training accuracy is notably higher than test accuracy, which may indicate overfitting.")
    return notes


def _frame(value: Any, columns: list[str]) -> pd.DataFrame:
    return value.loc[:, columns].copy() if isinstance(value, pd.DataFrame) and columns else pd.DataFrame(value, columns=columns or None)


def _series(value: Any, name: str) -> pd.Series:
    return value.copy().rename(name) if isinstance(value, pd.Series) else pd.Series(value, name=name)
