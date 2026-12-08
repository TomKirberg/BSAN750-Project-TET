"""Step 7: fit a classification or regression KNN model."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from src.formatting import display_metric_name, format_dataframe
from src.knn import fit_knn
from src.plots import confusion_table, render_confusion_matrix
from src.results import ModelResult, get_results, register_result
from src.state import get_features, get_problem_type, get_target, require_data, require_split
from src.theme import KU_BLUE
from src.ui import learn_box, page_header

page_header("k-Nearest Neighbors", 7)
learn_box("How does k-NN work?", "k-NN predicts from nearby training observations. Scaling prevents large-unit features from dominating distance. Small k can overfit noise; large k can underfit local patterns.")
require_data()
problem = get_problem_type()
if problem not in {"regression", "classification"}:
    st.info("k-NN supports regression and classification. Choose one in step 4.")
    st.stop()
split = require_split()
target, features = get_target(), get_features()
if split is None or not target or not features:
    st.info("Choose a target and features and create a split in step 4.")
    st.stop()
st.subheader("Settings")
left, middle, right = st.columns(3)
k = left.number_input("Number of neighbors (k)", min_value=1,
                      max_value=max(1, len(split["X_train"])), value=min(5, max(1, len(split["X_train"]))))
metric = middle.selectbox("Distance metric", ["euclidean", "manhattan"])
weights = right.selectbox("Neighbor weights", ["uniform", "distance"])
standardize = st.checkbox("Standardize features", value=True)
settings = {"k": int(k), "metric": metric, "weights": weights, "standardize": standardize}
positive_class = None
if problem == "classification":
    classes = sorted(pd.unique(split["y_train"]))
    if len(classes) == 2:
        positive_class = st.selectbox("Positive class for binary metrics", classes,
                                      index=len(classes) - 1)
        settings["positive_class"] = positive_class
previous = next((item for item in get_results(problem)
                 if item.method_name == "k-Nearest Neighbors" and item.target == target
                 and item.features == features and item.parameters == settings), None)
if st.button("Fit model", type="primary"):
    try:
        outcome = fit_knn(split, problem, target, features, int(k), metric, weights,
                          standardize, positive_class)
        tables = {"predictions": outcome.predictions, "k_curve": outcome.k_curve}
        if problem == "classification":
            classes = (list(outcome.estimator[-1].classes_)
                       if hasattr(outcome.estimator, "steps")
                       else list(outcome.estimator.classes_))
            tables["classes"] = classes
            tables["confusion"] = {sample: confusion_table(values["actual"], values["predicted"], classes)
                                    for sample, values in outcome.predictions.items()}
        register_result(ModelResult("k-Nearest Neighbors", problem, target, features,
                                    settings, outcome.metrics, tables=tables, notes=outcome.notes))
        st.success("k-NN fitted on the training data.")
        previous = get_results(problem)[-1]
    except (ValueError, TypeError) as exc:
        st.error(f"The model could not be fitted: {exc}")
if previous is None:
    st.info("Choose settings and select Fit model to train on the training split.")
    st.stop()
st.subheader("Results")
st.dataframe(format_dataframe(pd.DataFrame([{"Sample": sample.title(),
              **{display_metric_name(key, macro=problem == "classification" and len(pd.unique(split["y_train"])) > 2): value for key, value in values.items()}}
              for sample, values in previous.metrics.items() if values])),
              hide_index=True, use_container_width=True)
curve = previous.tables.get("k_curve", pd.DataFrame())
if not curve.empty:
    figure, axis = plt.subplots()
    axis.plot(curve["k"], curve["score"], marker="o", color=KU_BLUE)
    axis.axvline(previous.parameters["k"], linestyle="--", color=KU_BLUE)
    axis.set(xlabel="k", ylabel="Accuracy" if problem == "classification" else "RMSE",
             title=f"k versus performance ({curve['sample'].iloc[0]})")
    st.pyplot(figure)
    plt.close(figure)
for sample, predictions in previous.tables.get("predictions", {}).items():
    if problem == "regression":
        st.markdown(f"**{sample.title()} actual versus predicted**")
        st.scatter_chart(predictions.head(5000), x="actual", y="predicted")
        st.markdown(f"**{sample.title()} residuals**")
        st.scatter_chart(predictions.head(5000), x="predicted", y="residual")
    else:
        matrix = previous.tables.get("confusion", {}).get(sample)
        if isinstance(matrix, pd.DataFrame):
            render_confusion_matrix(matrix, f"knn-{sample}",
                                    f"{sample.title()} confusion matrix",
                                    list(pd.unique(split["y_train"])))
        elif matrix is not None:
            render_confusion_matrix(matrix, f"knn-{sample}",
                                    f"{sample.title()} confusion matrix",
                                    list(pd.unique(split["y_train"])))
st.subheader("Interpretation and warnings")
for note in previous.notes:
    st.warning(note) if note.startswith("Warning:") else st.write(note)
