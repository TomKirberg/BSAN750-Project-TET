"""Known-answer tests for display-only formatting helpers."""

import numpy as np
import pandas as pd

from src.formatting import (display_metric_name, format_dataframe, format_number,
                            format_p_value)
from src.plots import comparison_bar_chart
from src.results import ModelResult


def test_format_number_handles_rounding_missing_values_and_scale():
    assert format_number(0.9777777777777779) == "0.9778"
    assert format_number(-0.123456) == "-0.1235"
    assert format_number(0.000001) == "1.0000e-06"
    assert format_number(1234567.891) == "1.2346e+06"
    assert [format_number(value) for value in (None, np.nan, np.inf, -np.inf)] == [
        "n/a", "n/a", "n/a", "n/a"
    ]
    assert format_number(0.215346789) == "0.2153"


def test_format_p_value_and_metric_display_names():
    assert format_p_value(0.5) == "0.5000"
    assert format_p_value(1e-7) == "< 0.0001"
    assert {key: display_metric_name(key) for key in
            ("mae", "rmse", "r2", "f1", "roc_auc", "log_loss")} == {
        "mae": "MAE", "rmse": "RMSE", "r2": "R²", "f1": "F1",
        "roc_auc": "ROC AUC", "log_loss": "log loss"
    }
    assert display_metric_name("f1", macro=True) == "F1 (macro)"
    assert display_metric_name("precision", macro=True) == "precision (macro)"
    assert [display_metric_name(key) for key in ("accuracy", "precision", "recall")] == [
        "accuracy", "precision", "recall"
    ]


def test_formatting_does_not_mutate_model_result_values():
    raw_value = 0.9777777777777779
    result = ModelResult("Model", "classification", "label", ["x"], {},
                         {"test": {"accuracy": raw_value}})
    format_dataframe(pd.DataFrame([result.metrics["test"]]))
    assert result.metrics["test"]["accuracy"] == raw_value


def test_comparison_chart_has_one_figure_legend_below_axes():
    table = pd.DataFrame({"Method": ["A", "B"], "Train F1": [0.8, 0.7],
                          "Validation F1": [0.75, 0.72], "Test F1": [0.74, 0.69]})
    figure, axis = comparison_bar_chart(table, ["train", "validation", "test"], "F1")
    assert axis.get_legend() is None
    assert len(figure.legends) == 1
    assert len(figure.legends[0].get_texts()) == 3
    assert figure.legends[0].get_bbox_to_anchor()._bbox.y0 < 0.1
