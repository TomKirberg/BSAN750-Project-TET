"""Pure linear regression fitting and interpretation helpers."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor


@dataclass
class LinearRegressionOutcome:
    """Fitted OLS model and tables needed by the presentation page."""
    model: Any
    coefficients: pd.DataFrame
    summary: dict[str, Any]
    metrics: dict[str, dict[str, float]]
    predictions: dict[str, pd.DataFrame]
    vif: pd.DataFrame
    notes: list[str]


def fit_ols(split: dict[str, Any], problem_type: str, target: str,
            features: list[str], include_intercept: bool = True,
            confidence_level: float = 0.95) -> LinearRegressionOutcome:
    """Fit OLS on training data and compute split-specific results."""
    if problem_type != "regression":
        raise ValueError("Linear Regression requires a regression problem. Set it in step 4.")
    if not 0.90 <= confidence_level <= 0.99:
        raise ValueError("Choose a confidence level from 0.90 to 0.99.")
    if not features:
        raise ValueError("Choose at least one feature in step 4.")
    x_train = _as_frame(split.get("X_train"), features)
    y_train = _as_series(split.get("y_train"), target)
    if len(x_train) != len(y_train) or x_train.empty:
        raise ValueError("The training split is empty or inconsistent. Recreate the split in step 4.")
    if x_train.isna().any().any() or y_train.isna().any():
        raise ValueError("The training split contains missing values. Clean the data in step 2 and recreate the split.")
    design = sm.add_constant(x_train, has_constant="add") if include_intercept else x_train
    model = sm.OLS(y_train.astype(float), design.astype(float)).fit()
    alpha = 1 - confidence_level
    interval = model.conf_int(alpha=alpha)
    coefficient_table = pd.DataFrame({
        "Estimate": model.params,
        "Standard error": model.bse,
        "t": model.tvalues,
        "p-value": model.pvalues,
        "CI lower": interval.iloc[:, 0],
        "CI upper": interval.iloc[:, 1],
    })
    coefficient_table.index = ["Intercept" if name == "const" else str(name)
                               for name in coefficient_table.index]
    metrics: dict[str, dict[str, float]] = {"train": {}, "validation": {}, "test": {}}
    predictions: dict[str, pd.DataFrame] = {}
    for sample in ("train", "validation", "test"):
        x_values = split.get(f"X_{sample}")
        y_values = split.get(f"y_{sample}")
        if x_values is None or y_values is None or len(x_values) == 0:
            continue
        x_part = _as_frame(x_values, features)
        y_part = _as_series(y_values, target).astype(float)
        design_part = sm.add_constant(x_part, has_constant="add") if include_intercept else x_part
        predicted = model.predict(design_part.astype(float))
        metrics[sample] = {
            "rmse": float(np.sqrt(mean_squared_error(y_part, predicted))),
            "mae": float(mean_absolute_error(y_part, predicted)),
            "r2": float(r2_score(y_part, predicted)),
        }
        predictions[sample] = pd.DataFrame({
            "actual": y_part.to_numpy(), "predicted": np.asarray(predicted),
            "fitted": np.asarray(predicted),
            "residual": y_part.to_numpy() - np.asarray(predicted),
        }, index=y_part.index)
    vif = _vif_table(x_train)
    summary = {
        "n": int(model.nobs), "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "f_test_p_value": float(model.f_pvalue) if pd.notna(model.f_pvalue) else float("nan"),
        "aic": float(model.aic), "bic": float(model.bic),
    }
    notes = interpretation_notes(coefficient_table, metrics, vif, features,
                                 target, alpha)
    return LinearRegressionOutcome(model, coefficient_table, summary, metrics,
                                   predictions, vif, notes)


def _as_frame(values: Any, columns: list[str]) -> pd.DataFrame:
    """Normalize split features to a DataFrame with expected columns."""
    if isinstance(values, pd.DataFrame):
        return values.loc[:, columns].copy()
    return pd.DataFrame(values, columns=columns)


def _as_series(values: Any, name: str) -> pd.Series:
    """Normalize split target values to a Series."""
    if isinstance(values, pd.Series):
        return values.copy().rename(name)
    return pd.Series(values, name=name)


def _vif_table(features: pd.DataFrame) -> pd.DataFrame:
    """Calculate variance inflation factors for training features."""
    if features.shape[1] == 0:
        return pd.DataFrame(columns=["Feature", "VIF"])
    matrix = sm.add_constant(features.astype(float), has_constant="add").to_numpy()
    rows = []
    for index, column in enumerate(features.columns, start=1):
        try:
            value = float(variance_inflation_factor(matrix, index))
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            value = float("inf")
        rows.append({"Feature": column, "VIF": value})
    return pd.DataFrame(rows)


def interpretation_notes(coefficients: pd.DataFrame,
                         metrics: dict[str, dict[str, float]],
                         vif: pd.DataFrame, features: list[str], target: str,
                         alpha: float) -> list[str]:
    """Generate concise explanations and warnings from fitted diagnostics."""
    notes = []
    significant = [name for name, row in coefficients.iterrows()
                   if name != "Intercept" and row["p-value"] < alpha]
    if significant:
        notes.append(f"At the {100 * (1 - alpha):.0f}% confidence level, statistically significant predictors are: {', '.join(significant)}.")
    else:
        notes.append("No predictors are statistically significant at the selected confidence level.")
    for feature in features:
        if feature not in coefficients.index:
            continue
        estimate = coefficients.loc[feature, "Estimate"]
        notes.append(
            f"A one-unit increase in {feature} is associated with an estimated "
            f"{estimate:.4g}-unit change in {target}, holding the other features constant."
        )
    train_r2 = metrics.get("train", {}).get("r2")
    test_r2 = metrics.get("test", {}).get("r2")
    if train_r2 is not None and test_r2 is not None and train_r2 - test_r2 > 0.2:
        notes.append("Warning: training R² is more than 0.20 above test R², which may indicate overfitting.")
    if not vif.empty and (vif["VIF"] > 10).any():
        high = vif.loc[vif["VIF"] > 10, "Feature"].astype(str).tolist()
        notes.append(f"Warning: VIF exceeds 10 for {', '.join(high)}; these predictors may be strongly collinear.")
    return notes
