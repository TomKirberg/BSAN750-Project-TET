"""Unit tests for the OLS model logic."""

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from src.linear_regression import fit_ols
from src.results import ModelResult, get_results, register_result


def _known_split():
    x1 = np.linspace(-3, 3, 90)
    x2 = np.sin(np.arange(90) * 0.7)
    frame = pd.DataFrame({"x1": x1, "x2": x2})
    frame["y"] = 5 + 2 * x1 - 3 * x2
    split = {
        "X_train": frame.loc[:59, ["x1", "x2"]], "y_train": frame.loc[:59, "y"],
        "X_validation": frame.loc[60:74, ["x1", "x2"]], "y_validation": frame.loc[60:74, "y"],
        "X_test": frame.loc[75:, ["x1", "x2"]], "y_test": frame.loc[75:, "y"],
    }
    return split


def test_ols_recovers_known_coefficients_and_metrics():
    outcome = fit_ols(_known_split(), "regression", "y", ["x1", "x2"])
    assert outcome.coefficients.loc["Intercept", "Estimate"] == pytest.approx(5)
    assert outcome.coefficients.loc["x1", "Estimate"] == pytest.approx(2)
    assert outcome.coefficients.loc["x2", "Estimate"] == pytest.approx(-3)
    assert set(outcome.metrics) == {"train", "validation", "test"}
    assert set(outcome.metrics["test"]) == {"rmse", "mae", "r2"}


def test_model_result_can_be_registered_for_comparison():
    outcome = fit_ols(_known_split(), "regression", "y", ["x1", "x2"])
    st.session_state.results = []
    register_result(ModelResult("Linear Regression", "regression", "y", ["x1", "x2"],
                                {"include_intercept": True}, outcome.metrics,
                                notes=outcome.notes))
    assert get_results("regression")[0].method_name == "Linear Regression"


def test_wrong_problem_type_is_rejected_for_page_to_report():
    with pytest.raises(ValueError, match="requires a regression problem"):
        fit_ols(_known_split(), "classification", "y", ["x1", "x2"])
