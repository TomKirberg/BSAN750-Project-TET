"""Shared display-only number and metric label formatting."""

import math
from typing import Any

import pandas as pd


def format_number(value: Any, decimals: int = 4) -> str:
    """Format a finite number for display; never mutate stored model values."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    if abs(number) >= 1e6 or (number != 0 and round(number, decimals) == 0):
        return f"{number:.{decimals}e}"
    return f"{number:.{decimals}f}"


def format_percentage(value: Any, decimals: int = 1) -> str:
    """Format a proportion as a percentage for display."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{format_number(number * 100, decimals)}%"


def format_p_value(value: Any) -> str:
    """Format p-values consistently, including very small values."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return "< 0.0001" if number < 0.0001 else format_number(number, 4)


def display_metric_name(metric: str, macro: bool = False) -> str:
    """Return the canonical display label for a metric key."""
    key = str(metric).lower().strip()
    if key.endswith("_macro"):
        key, macro = key[:-6], True
    labels = {"rmse": "RMSE", "mae": "MAE", "r2": "R²", "f1": "F1",
              "roc_auc": "ROC AUC", "log_loss": "log loss",
              "accuracy": "accuracy", "precision": "precision",
              "recall": "recall", "inertia": "Inertia",
              "silhouette": "Silhouette"}
    label = labels.get(key, key.replace("_", " "))
    if macro and key in {"f1", "precision", "recall"}:
        label += " (macro)"
    return label


def format_dataframe(frame: pd.DataFrame, decimals_by_column: dict[str, int] | None = None,
                     p_value_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Return a display copy with numeric columns formatted as strings."""
    display = frame.copy()
    overrides = decimals_by_column or {}
    p_columns = {str(column).lower() for column in p_value_columns}
    for column in display.columns:
        series = display[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        lowered = str(column).lower()
        if lowered in p_columns or "p-value" in lowered or "p_value" in lowered:
            display[column] = series.map(format_p_value)
            continue
        decimals = overrides.get(column)
        if decimals is None:
            if "aic" in lowered or "bic" in lowered or "inertia" in lowered:
                decimals = 2
            elif "correlation" in lowered or lowered in {"r", "pearson", "spearman"}:
                decimals = 3
            elif "%" in str(column) or "percent" in lowered:
                decimals = 1
            elif pd.api.types.is_integer_dtype(series):
                decimals = 0
            else:
                decimals = 4
        display[column] = series.map(lambda value: format_number(value, decimals))
    return display
