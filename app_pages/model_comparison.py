"""Step 9: compare saved model results for the current problem."""

import math
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.comparison import (common_metrics, compare_results,
                            display_comparison_table, format_settings,
                            metric_availability)
from src.formatting import display_metric_name, format_dataframe, format_number
from src.plots import comparison_bar_chart, render_confusion_matrix
from src.registry import visible_modules
from src.results import get_results
from src.state import (get_dataset_name, get_features, get_problem_type, get_split,
                       get_split_parameters, get_target, require_data)
from src.ui import learn_box, page_header


def _metric_value(result, sample: str, metric: str):
    return ((getattr(result, "metrics", None) or {}).get(sample) or {}).get(metric)


def _number(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


page_header("Model Comparison & Results", 9)
learn_box("How should models be compared?", "Use the same split when comparing methods. If a validation set exists, use it for model selection and reserve test metrics for a final check. Small metric differences may not be meaningful.")
frame = require_data()
problem = get_problem_type()
target = get_target()
features = get_features()
split = get_split()
split_parameters = get_split_parameters() or {}
results = get_results(problem)
dataset_name = get_dataset_name() or "Current dataset"

samples = ("train", "validation", "test")
sample_sizes: dict[str, int | None] = {}
for sample in samples:
    values = split.get(f"X_{sample}") if split else None
    sample_sizes[sample] = len(values) if values is not None else None
size_summary = " | ".join(
    f"{sample.title()} n={sample_sizes[sample] if sample_sizes[sample] is not None else '—'}"
    for sample in samples
)
seed = split_parameters.get("seed")
if seed is None:
    seed = next((result.parameters.get("seed") for result in results
                 if getattr(result, "parameters", None)
                 and result.parameters.get("seed") is not None), None)
st.caption(f"Dataset: {dataset_name} | Problem type: {problem.title() if problem else 'Not set'} | Target: {target or 'None'} | Features: {len(features)} | {size_summary} | Seed: {seed if seed is not None else '—'}")
score_effects = [f"{sample.title()} {format_number(100 / size, 2)} pp" for sample, size in sample_sizes.items()
                 if size]
if score_effects:
    st.caption("One observation changes a percentage-based score by about 100/n: "
               + " | ".join(score_effects) + ".")

class_count = None
if problem == "classification":
    if split and split.get("y_train") is not None:
        class_count = pd.Series(split["y_train"]).nunique()
    elif target and target in frame:
        class_count = frame[target].nunique()
is_multiclass = problem == "classification" and class_count is not None and class_count > 2
availability = metric_availability(results)
all_metric_labels = {
    metric: display_metric_name(metric, macro=is_multiclass)
    for metric in availability
}
if problem in {"regression", "classification"}:
    st.caption("The test set is the final check and should not be used to choose a model.")

if problem is None:
    st.info("Choose a problem type in step 4 before comparing models.")
elif problem == "clustering":
    cluster_result = next((item for item in results
                           if item.method_name == "K-Means Clustering"), None)
    if cluster_result is None:
        st.info("Run K-Means Clustering to see its cluster summary.")
    else:
        train_metrics = (getattr(cluster_result, "metrics", None) or {}).get("train", {}) or {}
        st.dataframe(format_dataframe(pd.DataFrame([{"k": (getattr(cluster_result, "parameters", None) or {}).get("k", "—"),
                  "Inertia": train_metrics.get("inertia"),
                  "Silhouette": train_metrics.get("silhouette")}]), {"Inertia": 2}), hide_index=True)
        st.dataframe(format_dataframe((getattr(cluster_result, "tables", None) or {}).get("sizes", pd.DataFrame())))
else:
    if len(results) < 2:
        completed_names = {getattr(result, "method_name", None) for result in results}
        open_names = [module.title for module in visible_modules(problem)
                      if module.group == "Methods" and module.title not in completed_names]
        if results:
            st.info("Run another method to compare models. Still available: "
                    + (", ".join(open_names) if open_names else "no other methods") + ".")
        else:
            st.info("Run at least two methods to compare models. Available methods: "
                    + (", ".join(open_names) if open_names else "none") + ".")
    metric_options = common_metrics(results)
    incomplete_metrics = [
        f"{all_metric_labels[metric]}: {', '.join(missing)}"
        for metric, missing in availability.items() if missing
    ]
    if incomplete_metrics:
        st.caption("Metrics not recorded for every model: " + "; ".join(incomplete_metrics)
                   + ". Missing values appear as n/a in model details; older saved results may lack the shared metric keys.")
    if not metric_options:
        st.info("No metrics are available for all registered models yet. Review the model details below for recorded values.")
    else:
        metric_labels = {metric: all_metric_labels[metric] for metric in metric_options}
        label_to_metric = {label: metric for metric, label in metric_labels.items()}
        default_metric = "rmse" if problem == "regression" else ("f1" if "f1" in metric_options else "accuracy")
        display_options = list(metric_labels.values())
        default_label = metric_labels.get(default_metric, display_options[0])
        selected_label = st.selectbox("Metric to compare", display_options,
                                      index=display_options.index(default_label))
        metric = label_to_metric[selected_label]
        has_validation = any(_number(_metric_value(result, "validation", metric)) is not None
                             for result in results)
        rank_split = "validation" if has_validation else "test"
        if not has_validation:
            st.warning("No validation values are available. Ranking by test uses the test set for model selection and limits its role as a final check.")
        table, summary = compare_results(results, metric, rank_split,
                                         metric_label=selected_label,
                                         multiclass=is_multiclass)
        st.subheader("Results")
        display_table = display_comparison_table(table, selected_label)
        st.caption(f"Comparison metric: {selected_label}")
        st.dataframe(display_table, hide_index=True, use_container_width=True)
        st.write(summary.replace(
            " The test set is the final check and should not be used to choose a model.", ""))

        missing_samples = []
        for result in results:
            for sample in samples:
                if _number(_metric_value(result, sample, metric)) is not None:
                    continue
                reason = (f"no {sample} sample in the active split"
                          if sample_sizes[sample] is None
                          else "the saved result has no value for this metric/sample")
                missing_samples.append(f"{result.method_name}: {sample} ({reason})")
        if missing_samples:
            st.caption("Unavailable values: " + "; ".join(missing_samples) + ".")

        chart_samples = [sample for sample in samples
                         if sample_sizes[sample] is not None or any(
                             _number(_metric_value(result, sample, metric)) is not None
                             for result in results)]
        if chart_samples and len(table):
            figure, _axis = comparison_bar_chart(
                table, chart_samples, selected_label,
                bounded_score=metric in {"accuracy", "precision", "recall", "f1", "roc_auc"},
            )
            st.pyplot(figure)
            plt.close(figure)
        st.download_button("Download comparison as CSV",
                           display_comparison_table(table, selected_label).to_csv(index=False),
                           file_name="model_comparison.csv", mime="text/csv")

st.subheader("Workflow checklist")
for module in visible_modules(problem):
    if module.group == "Methods":
        completed = any(result.method_name == module.title for result in results)
        st.write(f"{'✓' if completed else '○'} {module.title}: {'Run' if completed else 'Open'}")

st.subheader("Model details")
for index, result in enumerate(results):
    with st.expander(result.method_name):
        result_parameters = getattr(result, "parameters", None) or {}
        settings_text = format_settings(result, is_multiclass) if result_parameters else "—"
        st.caption(f"Settings: {settings_text}")
        result_metrics = getattr(result, "metrics", None) or {}
        metric_rows = []
        for sample in samples:
            values = result_metrics.get(sample, {}) or {}
            for metric_key, display_label in all_metric_labels.items():
                value = _number(values.get(metric_key))
                metric_rows.append({"Sample": sample.title(), "Metric": display_label,
                                    "Value": format_number(value)})
        st.dataframe(metric_rows, hide_index=True, use_container_width=True)
        result_tables = getattr(result, "tables", None) or {}
        for table_key in ("summary", "coefficients"):
            detail = result_tables.get(table_key)
            if detail is not None:
                st.markdown(f"**{table_key.title()}**")
                st.dataframe(format_dataframe(detail) if isinstance(detail, pd.DataFrame) else
                             format_dataframe(pd.DataFrame([detail])) if isinstance(detail, dict) else detail,
                             use_container_width=True)
        matrices = result_tables.get("confusion", {}) or {}
        class_names = result_tables.get("classes")
        if class_names is None and split and split.get("y_train") is not None:
            class_names = list(pd.unique(split["y_train"]))
        if class_names is None and target and target in frame:
            class_names = list(pd.unique(frame[target].dropna()))
        if isinstance(matrices, dict):
            for sample, matrix in matrices.items():
                render_confusion_matrix(matrix,
                                        f"comparison-{index}-{result.method_name.lower().replace(' ', '-')}-{sample}",
                                        f"{sample.title()} confusion matrix",
                                        class_names)
        for note in getattr(result, "notes", []) or []:
            st.warning(note) if str(note).startswith("Warning:") else st.write(note)

with st.container(border=True):
    st.markdown("**Limits of this comparison**")
    st.markdown("- Results use one split; a different split can change the ranking.\n"
                "- Small test sets vary more from one observation to another.\n"
                "- A model has not been meaningfully tuned unless several settings were tried.\n"
                "- Cleaning and feature choices affect every result.")
