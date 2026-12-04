"""Step 5: fit and interpret an ordinary least-squares regression model."""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import statsmodels.api as sm
import streamlit as st

from src.formatting import display_metric_name, format_dataframe
from src.linear_regression import fit_ols
from src.results import ModelResult, get_results, register_result
from src.state import get_features, get_problem_type, get_target, require_data, require_split
from src.theme import DARK_BLUE, KU_BLUE
from src.ui import learn_box, page_header

page_header("Linear Regression", 5)
learn_box(
    "How does linear regression work?",
    "Ordinary least squares estimates a linear relationship between input features and a numeric outcome. Coefficients describe the expected change in the outcome for a one-unit feature change, holding other included features constant.",
)
require_data()
if get_problem_type() != "regression":
    st.info("Linear Regression needs a regression problem and a split. Choose the problem type and create a split in step 4.")
    st.stop()
split = require_split()
target = get_target()
features = get_features()
if not target or not features:
    st.info("Choose a target and at least one feature in step 4 before fitting Linear Regression.")
    st.stop()

st.subheader("Settings")
include_intercept = st.checkbox("Include an intercept", value=True)
confidence_level = st.slider("Confidence level", 0.90, 0.99, 0.95, 0.01)
if st.button("Fit model", type="primary"):
    try:
        outcome = fit_ols(split, "regression", target, features,
                          include_intercept, confidence_level)
        parameters = {"include_intercept": include_intercept,
                      "confidence_level": confidence_level}
        result = ModelResult(
            method_name="Linear Regression", problem_type="regression", target=target,
            features=features, parameters=parameters, metrics=outcome.metrics,
            tables={"coefficients": outcome.coefficients,
                    "summary": outcome.summary, "vif": outcome.vif,
                    "predictions": outcome.predictions},
            notes=outcome.notes,
        )
        register_result(result)
        st.success("Linear Regression fitted on the training data.")
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        st.error(f"The model could not be fitted: {exc}")

settings = {"include_intercept": include_intercept,
            "confidence_level": confidence_level}
matching_results = [result for result in get_results("regression")
                    if result.method_name == "Linear Regression"
                    and result.target == target and result.features == features
                    and result.parameters == settings]
if matching_results:
    result = matching_results[-1]
    st.subheader("Results")
    st.markdown("**Model summary**")
    st.dataframe(format_dataframe(pd.DataFrame([result.tables["summary"]]),
                                  {"aic": 2, "bic": 2}), hide_index=True, use_container_width=True)
    st.markdown("**Performance by sample**")
    metric_rows = [{"Sample": sample.title(), **{display_metric_name(key): value for key, value in metrics.items()}}
                   for sample, metrics in result.metrics.items() if metrics]
    st.dataframe(format_dataframe(pd.DataFrame(metric_rows)), hide_index=True, use_container_width=True)
    st.markdown("**Coefficients and confidence intervals**")
    st.dataframe(format_dataframe(result.tables["coefficients"], p_value_columns=("p-value",)), use_container_width=True)
    st.markdown("**Variance inflation factors (VIF)**")
    st.dataframe(format_dataframe(result.tables["vif"]), hide_index=True, use_container_width=True)
    predictions = result.tables["predictions"]
    test_predictions = predictions.get("test")
    if test_predictions is not None and not test_predictions.empty:
        st.markdown("**Actual versus predicted (test set)**")
        figure, axis = plt.subplots()
        axis.scatter(test_predictions["actual"], test_predictions["predicted"], color=KU_BLUE)
        limits = [min(test_predictions["actual"].min(), test_predictions["predicted"].min()),
                  max(test_predictions["actual"].max(), test_predictions["predicted"].max())]
        axis.plot(limits, limits, color=DARK_BLUE)
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
        axis.set_title("Test actual versus predicted")
        st.pyplot(figure)
        plt.close(figure)
    train_predictions = predictions.get("train")
    if train_predictions is not None and not train_predictions.empty:
        residuals = train_predictions["residual"]
        st.markdown("**Residuals versus fitted (training set)**")
        st.scatter_chart(train_predictions, x="fitted", y="residual")
        diagnostics_left, diagnostics_right = st.columns(2)
        with diagnostics_left:
            figure, axis = plt.subplots()
            sm.qqplot(residuals, line="45", ax=axis)
            axis.set_title("Q-Q plot of training residuals")
            st.pyplot(figure)
            plt.close(figure)
        with diagnostics_right:
            figure, axis = plt.subplots()
            axis.hist(residuals, bins=20)
            axis.set_title("Training residuals")
            axis.set_xlabel("Residual")
            st.pyplot(figure)
            plt.close(figure)
    st.subheader("Interpretation and warnings")
    for note in result.notes:
        if note.startswith("Warning:"):
            st.warning(note)
        else:
            st.write(f"- {note}")
    with st.expander("What to look for in the diagnostic plots"):
        st.write("Residuals should be scattered around zero without a curve or funnel shape. A roughly straight Q-Q pattern suggests residuals are close to normal; a histogram can show skew or heavy tails. These plots help check model assumptions and should be interpreted alongside the validation and test metrics.")
else:
    st.info("Choose settings and select Fit model to train on the training split and view results.")
