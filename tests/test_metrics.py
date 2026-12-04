"""Known-answer tests for shared classification and regression metrics."""

import numpy as np

from src.metrics import classification_metrics, regression_metrics


def test_binary_classification_metrics_use_the_last_class_as_positive():
    actual = [0, 0, 1, 1]
    predicted = [0, 1, 1, 1]
    probabilities = [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.1, 0.9]]
    result = classification_metrics(actual, predicted, probabilities, [0, 1])
    assert result["accuracy"] == 0.75
    assert np.isclose(result["precision"], 2 / 3)
    assert result["recall"] == 1.0
    assert np.isclose(result["f1"], 0.8)
    assert result["roc_auc"] == 0.75
    assert np.isclose(result["log_loss"], -np.mean(np.log([0.9, 0.2, 0.7, 0.9])))


def test_three_class_metrics_are_macro_averages():
    actual = ["a", "b", "c"]
    predicted = ["a", "b", "b"]
    probabilities = [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.2, 0.6, 0.2]]
    result = classification_metrics(actual, predicted, probabilities, ["a", "b", "c"])
    assert result["accuracy"] == 2 / 3
    assert result["precision"] == 0.5
    assert np.isclose(result["recall"], 2 / 3)
    assert np.isclose(result["f1"], 5 / 9)
    assert "roc_auc" not in result
    assert "log_loss" in result


def test_regression_metrics_match_hand_calculated_values():
    result = regression_metrics([1, 2, 3], [1, 2, 2])
    assert np.isclose(result["rmse"], np.sqrt(1 / 3))
    assert np.isclose(result["mae"], 1 / 3)
    assert result["r2"] == 0.5
