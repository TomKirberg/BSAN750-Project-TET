"""Pure comparison, settings formatting, ranking, and summary helpers."""

import math
from typing import Any

import pandas as pd

from src.formatting import format_number, format_percentage
from src.results import ModelResult


LOWER_IS_BETTER = {"rmse", "mae", "log_loss", "inertia"}


def format_settings(result: ModelResult, multiclass: bool | None = None) -> str:
    """Format only relevant, populated settings in a readable short form."""
    parameters = getattr(result, "parameters", None) or {}
    tables = getattr(result, "tables", None) or {}
    summary = tables.get("summary", {}) or {}
    class_count = summary.get("classes") if isinstance(summary, dict) else None
    if class_count is None:
        stored_classes = tables.get("classes")
        class_count = len(stored_classes) if stored_classes is not None else None
    if result.method_name == "Logistic Regression":
        if result.problem_type == "classification" and (
            multiclass is True
            or
            (class_count is not None and class_count > 2)
            or ("positive_class" in parameters and parameters.get("positive_class") is None)
        ):
            return "multiclass"
        fields = (
            ("positive_class", "positive class"),
            ("cutoff", "cutoff"),
            ("false_positive_cost", "false-positive cost"),
            ("false_negative_cost", "false-negative cost"),
        )
        return _format_fields(parameters, fields)
    if result.method_name == "k-Nearest Neighbors":
        fields = (("k", "k"), ("metric", "distance"), ("weights", "weights"),
                  ("positive_class", "positive class"))
        values = _formatted_values(parameters, fields)
        if parameters.get("standardize") is not None:
            values.append(f"standardized: {'yes' if parameters['standardize'] else 'no'}")
        return ", ".join(values) or "Default settings"
    if result.method_name == "K-Means Clustering":
        fields = (("k", "k"), ("seed", "seed"), ("n_init", "n_init"))
        values = _formatted_values(parameters, fields)
        if parameters.get("standardize") is not None:
            values.append(f"standardized: {'yes' if parameters['standardize'] else 'no'}")
        return ", ".join(values) or "Default settings"
    if result.method_name == "Linear Regression":
        values = []
        if parameters.get("include_intercept") is not None:
            values.append(f"intercept: {'yes' if parameters['include_intercept'] else 'no'}")
        if parameters.get("confidence_level") is not None:
            values.append(f"confidence level: {format_percentage(parameters['confidence_level'], 0)}")
        return ", ".join(values) or "Default settings"
    return _format_fields(parameters, tuple((key, key.replace("_", " ")) for key in parameters))


def compare_results(results: list[ModelResult], metric: str,
                    rank_split: str,
                    metric_label: str | None = None,
                    multiclass: bool = False) -> tuple[pd.DataFrame, str]:
    """Build a safe comparison table and a cautious plain-language summary."""
    if rank_split not in {"validation", "test"}:
        raise ValueError("Rank on validation or test metrics.")
    label = metric_label or metric
    rows: list[dict[str, Any]] = []
    for result in results:
        metrics = getattr(result, "metrics", None) or {}
        row: dict[str, Any] = {"Method": getattr(result, "method_name", "Unknown method"),
                               "Settings": format_settings(result, multiclass)}
        for sample in ("train", "validation", "test"):
            raw_value = (metrics.get(sample, {}) or {}).get(metric)
            row[f"{sample.title()} {label}"] = _finite_number(raw_value)
        train, test = row[f"Train {label}"], row[f"Test {label}"]
        row["Train-test gap"] = (
            float(test - train) if train is not None and test is not None and metric in LOWER_IS_BETTER
            else float(train - test) if train is not None and test is not None
            else None
        )
        rows.append(row)
    table = pd.DataFrame(rows, columns=["Method", "Settings", f"Train {label}",
                                        f"Validation {label}", f"Test {label}",
                                        "Train-test gap"])
    if not results:
        return table, _append_test_set_guidance("No model results are registered for this problem type.")
    rank_column = f"{rank_split.title()} {label}"
    ranked_values = [(_finite_number(row[rank_column]), row["Method"])
                     for row in rows if _finite_number(row[rank_column]) is not None]
    if not ranked_values:
        message = (f"Only one model ({results[0].method_name}) is registered; there is no "
                   "model comparison yet." if len(results) == 1 else
                   f"No models have a {rank_split} value for {label}.")
        return table, _append_test_set_guidance(message)
    if len(results) == 1:
        summary = f"Only one model ({results[0].method_name}) is registered; there is no model comparison yet."
        return table, _append_test_set_guidance(summary)
    if len(ranked_values) == 1:
        summary = (f"Only {ranked_values[0][1]} has a {rank_split} value for {label}; "
                   "there is not enough comparable data to rank the models.")
        return table, _append_test_set_guidance(summary)

    ascending = metric in LOWER_IS_BETTER
    best_value = (min(value for value, _ in ranked_values) if ascending
                  else max(value for value, _ in ranked_values))
    tied_names = [name for value, name in ranked_values
                  if math.isclose(value, best_value, rel_tol=0.0, abs_tol=1e-9)]
    if len(tied_names) > 1:
        summary = (f"{', '.join(tied_names)} are tied for the best {rank_split} "
                   f"{label} ({format_number(best_value)}); neither is ranked ahead of the other. "
                   "Small metric differences may not be meaningful.")
    else:
        winner = tied_names[0]
        summary = (f"{winner} has the best {rank_split} {label} ({format_number(best_value)}) "
                   "among the saved models. Small metric differences may not be meaningful; "
                   "compare uncertainty and practical context too.")
        second_best = (sorted(value for value, _ in ranked_values)[1] if ascending
                       else sorted((value for value, _ in ranked_values), reverse=True)[1])
        if abs(second_best - best_value) / max(abs(best_value), abs(second_best), 1e-12) < 0.05:
            summary += " The leading results differ by less than 5%, so treat them as similar."
        winner_row = next(row for row in rows if row["Method"] == winner)
        gap = winner_row["Train-test gap"]
        test_value = winner_row[f"Test {label}"]
        if gap is not None and test_value is not None and gap > 0.15 * max(abs(test_value), 1e-12):
            summary += " Warning: the train-test gap may indicate overfitting."

    if rank_split == "validation":
        test_ranked = [(_finite_number(row[f"Test {label}"]), row["Method"])
                       for row in rows if _finite_number(row[f"Test {label}"]) is not None]
        if test_ranked:
            test_best = (min(value for value, _ in test_ranked) if ascending
                         else max(value for value, _ in test_ranked))
            test_names = {name for value, name in test_ranked
                          if math.isclose(value, test_best, rel_tol=0.0, abs_tol=1e-9)}
            if test_names != set(tied_names):
                summary += (" The test ranking differs from validation; this is expected and "
                            "is no reason to switch models.")
    return table, _append_test_set_guidance(summary)


def common_metrics(results: list[ModelResult]) -> list[str]:
    """Return metrics with at least one saved value in every registered result."""
    if not results:
        return []
    sets = [_result_metric_names(result) for result in results]
    return sorted(set.intersection(*sets)) if sets else []


def metric_availability(results: list[ModelResult]) -> dict[str, list[str]]:
    """List registered models that have no saved values for each metric."""
    all_names = set().union(*(_result_metric_names(result) for result in results)) if results else set()
    return {
        metric: [getattr(result, "method_name", "Unknown method")
                 for result in results if metric not in _result_metric_names(result)]
        for metric in sorted(all_names)
    }


def display_comparison_table(table: pd.DataFrame,
                             metric_label: str | None = None) -> pd.DataFrame:
    """Return a compact table with four-decimal values and n/a for missing data."""
    display = table.copy()
    if metric_label:
        display = display.rename(columns={
            f"Train {metric_label}": "Train",
            f"Validation {metric_label}": "Val",
            f"Test {metric_label}": "Test",
            "Train-test gap": "Gap",
        })
    for column in display.columns:
        if column in {"Method", "Settings"}:
            continue
        display[column] = display[column].map(
            lambda value: format_number(_finite_number(value))
            if _finite_number(value) is not None else "n/a"
        )
    return display


def _result_metric_names(result: ModelResult) -> set[str]:
    metrics = getattr(result, "metrics", None) or {}
    return {key for values in metrics.values() for key, value in (values or {}).items()
            if _finite_number(value) is not None}


def _format_fields(parameters: dict[str, Any],
                   fields: tuple[tuple[str, str], ...]) -> str:
    values = _formatted_values(parameters, fields)
    return ", ".join(values) or "Default settings"


def _formatted_values(parameters: dict[str, Any],
                      fields: tuple[tuple[str, str], ...]) -> list[str]:
    values = []
    for key, label in fields:
        value = parameters.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            value = "yes" if value else "no"
        elif key == "cutoff":
            value = format_number(value, 2)
        values.append(f"{label}: {value}" if key not in {"k", "cutoff"}
                      else f"{label} = {value}")
    return values


def _finite_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _append_test_set_guidance(summary: str) -> str:
    return (summary + " The test set is the final check and should not be used to choose a model.")
