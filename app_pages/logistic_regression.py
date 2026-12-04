"""Step 6: fit binary or multiclass logistic regression."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_curve)

from src.formatting import display_metric_name, format_dataframe, format_number
from src.logistic_regression import fit_logistic
from src.plots import confusion_table, render_confusion_matrix
from src.results import ModelResult, get_results, register_result
from src.state import get_features, get_problem_type, get_target, require_data, require_split
from src.theme import DARK_BLUE, KU_BLUE
from src.ui import learn_box, page_header

page_header("Logistic Regression", 6)
learn_box("How does logistic regression work?", "It estimates class probabilities from feature values. For binary outcomes, odds ratios describe the change in odds for a one-unit feature increase, holding other features constant. Multiclass models use standardized features, with scaling fitted on training data only.")
require_data()
if get_problem_type() != "classification":
    st.info("Logistic Regression supports classification. Choose classification in step 4.")
    st.stop()
split = require_split()
target, features = get_target(), get_features()
if split is None or not target or not features:
    st.info("Choose a target and features and create a split in step 4.")
    st.stop()
classes = sorted(pd.unique(split["y_train"]))
if len(classes) < 2:
    st.info("The training split needs at least two classes. Recreate the split in step 4.")
    st.stop()
st.subheader("Settings")
positive, cutoff, fp_cost, fn_cost = None, 0.5, None, None
if len(classes) == 2:
    positive = st.selectbox("Positive class", classes, index=len(classes) - 1)
    use_costs = st.checkbox("Use false-positive and false-negative costs")
    if use_costs:
        left, right = st.columns(2)
        fp_cost = left.number_input("Cost of a false positive", min_value=0.0, value=1.0)
        fn_cost = right.number_input("Cost of a false negative", min_value=0.0, value=1.0)
        cost_cutoff = fp_cost / (fp_cost + fn_cost) if fp_cost + fn_cost else 0.5
        st.caption(f"Cost-based starting cutoff: {format_number(cost_cutoff, 2)}; adjust it below if needed.")
        cutoff = st.slider("Probability cutoff", 0.01, 0.99, float(min(.99, max(.01, cost_cutoff))), 0.01)
    else:
        cutoff = st.slider("Probability cutoff", 0.01, 0.99, 0.50, 0.01)
settings = {"positive_class": positive, "cutoff": cutoff,
            "false_positive_cost": fp_cost, "false_negative_cost": fn_cost}
previous = next((item for item in get_results("classification")
                 if item.method_name == "Logistic Regression" and item.target == target
                 and item.features == features), None)
if st.button("Fit model", type="primary") or previous is not None:
    try:
        outcome = fit_logistic(split, target, features, positive, cutoff, fp_cost, fn_cost)
        tables = {"coefficients": outcome.coefficients, "summary": outcome.summary,
                  "predictions": outcome.predictions, "classes": outcome.classes,
                  "confusion": {sample: confusion_table(values["actual"], values["predicted"], outcome.classes)
                                for sample, values in outcome.predictions.items()}}
        register_result(ModelResult("Logistic Regression", "classification", target,
                                    features, settings, outcome.metrics, tables=tables,
                                    notes=outcome.notes))
        st.success("Logistic Regression fitted on the training data.")
        previous = get_results("classification")[-1]
    except (ValueError, TypeError) as exc:
        st.error(f"The model could not be fitted: {exc}")
if previous is None:
    st.info("Select settings and choose Fit model to train on the training split.")
    st.stop()
st.subheader("Results")
st.dataframe(format_dataframe(pd.DataFrame([previous.tables.get("summary", {})]),
                              {"aic": 2, "bic": 2}), hide_index=True, use_container_width=True)
st.dataframe(format_dataframe(previous.tables.get("coefficients", pd.DataFrame()),
                               p_value_columns=("p-value", "P>|z|")), use_container_width=True)
st.dataframe(format_dataframe(pd.DataFrame([{"Sample": sample.title(),
              **{display_metric_name(key, macro=len(classes) > 2): value for key, value in values.items()}}
              for sample, values in previous.metrics.items() if values])),
              hide_index=True, use_container_width=True)
for sample, values in previous.tables.get("confusion", {}).items():
    render_confusion_matrix(values, f"logistic-regression-{sample}",
                            f"{sample.title()} confusion matrix",
                            list(pd.unique(split["y_train"])))
prediction = previous.tables.get("predictions", {}).get("test")
if prediction is not None and "positive_probability" in prediction:
    actual = prediction["actual"] == positive
    if actual.nunique() == 2:
        figure, axis = plt.subplots(1, 2, figsize=(9, 3.5))
        plotted = prediction.head(5000)
        actual = plotted["actual"] == positive
        fpr, tpr, _ = roc_curve(actual, plotted["positive_probability"])
        axis[0].plot(fpr, tpr, color=KU_BLUE)
        axis[0].plot([0, 1], [0, 1], color=DARK_BLUE, linestyle="--")
        axis[0].set(title="Test ROC curve", xlabel="False positive rate", ylabel="True positive rate")
        precision, recall, _ = precision_recall_curve(actual, plotted["positive_probability"])
        axis[1].plot(recall, precision, color=KU_BLUE)
        axis[1].set(title="Test precision-recall curve", xlabel="Recall", ylabel="Precision")
        st.pyplot(figure)
        plt.close(figure)
        st.caption(f"Test average precision: {format_number(average_precision_score(actual, plotted['positive_probability']), 3)}")
st.subheader("Interpretation and warnings")
for note in previous.notes:
    st.warning(note) if note.startswith("Warning:") else st.write(note)
