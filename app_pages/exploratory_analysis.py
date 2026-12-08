"""Step 2: explore distributions, relationships, and possible outliers."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from src.formatting import format_dataframe
from src.eda import (correlation_matrix, filter_correlation_matrix, outlier_summary,
                     strong_correlation_pairs, target_correlations)
from src.splitting import encode_categorical_features
from src.state import get_features, get_problem_type, get_target, require_data
from src.theme import CRIMSON, LIGHT_BLUE_GREY, KU_BLUE, WHITE
from src.ui import learn_box, page_header


@st.cache_data(show_spinner=False)
def _cached_correlations(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    return correlation_matrix(frame, method)


@st.cache_data(show_spinner=False)
def _cached_pairs(frame: pd.DataFrame, threshold: float, method: str) -> pd.DataFrame:
    return strong_correlation_pairs(frame, threshold, method)


@st.cache_data(show_spinner=False)
def _cached_outliers(frame: pd.DataFrame) -> pd.DataFrame:
    return outlier_summary(frame)


page_header("Exploratory Analysis", 2)
learn_box(
    "What is exploratory analysis?",
    "Exploratory analysis uses summaries and plots to understand distributions, relationships, and unusual observations before choosing a model. It is read-only: your working dataset is not changed.",
)
frame = require_data()
numeric_columns = list(frame.select_dtypes(include="number").columns)
categorical_columns = list(frame.select_dtypes(exclude="number").columns)
target = get_target()
problem_type = get_problem_type()

st.subheader("Settings")
st.caption("Plots use at most 5,000 sampled rows where individual observations are shown.")
sample = frame.sample(n=min(len(frame), 5000), random_state=42) if len(frame) > 5000 else frame

st.subheader("Univariate")
if numeric_columns:
    numeric_column = st.selectbox("Numeric column", numeric_columns)
    bins = st.slider("Histogram bins", min_value=5, max_value=60, value=20)
    numeric_sample = sample[numeric_column].dropna()
    if not numeric_sample.empty:
        counts, edges = np.histogram(numeric_sample, bins=bins)
        histogram = pd.DataFrame({"Count": counts}, index=np.round((edges[:-1] + edges[1:]) / 2, 3))
        st.markdown("**Histogram**")
        st.bar_chart(histogram)
        figure, axis = plt.subplots()
        axis.boxplot(numeric_sample.to_numpy())
        axis.set_ylabel(numeric_column)
        axis.set_title(f"Boxplot: {numeric_column}")
        st.pyplot(figure)
        plt.close(figure)
else:
    st.info("No numeric columns are available for histograms or boxplots.")
if categorical_columns:
    categorical_column = st.selectbox("Categorical column", categorical_columns)
    st.markdown("**Most common categories**")
    st.bar_chart(sample[categorical_column].value_counts(dropna=False).head(20))
else:
    st.info("No categorical columns are available for a category bar chart.")

st.subheader("Bivariate")
if len(numeric_columns) >= 2:
    left, right = st.columns(2)
    with left:
        x_column = st.selectbox("X axis", numeric_columns, index=0)
    y_options = [column for column in numeric_columns if column != x_column]
    with right:
        y_column = st.selectbox("Y axis", y_options, index=0)
    color_options = list(categorical_columns)
    if target and problem_type == "classification" and target in frame.columns and target not in color_options:
        color_options.append(target)
    color_column = st.selectbox("Color by (optional)", ["None", *color_options])
    scatter_data = sample[[x_column, y_column] + ([color_column] if color_column != "None" else [])].dropna()
    if color_column != "None":
        scatter_data = scatter_data.copy()
        scatter_data[color_column] = scatter_data[color_column].astype("string")
        st.scatter_chart(scatter_data, x=x_column, y=y_column, color=color_column)
    else:
        st.scatter_chart(scatter_data, x=x_column, y=y_column)
else:
    st.info("Choose at least two numeric columns for a scatter plot.")

if numeric_columns and categorical_columns:
    box_numeric = st.selectbox("Numeric value for grouped boxplot", numeric_columns)
    box_category = st.selectbox("Group by category", categorical_columns)
    grouped = sample[[box_numeric, box_category]].dropna().groupby(box_category, observed=True)[box_numeric]
    box_values = [values.to_numpy() for _, values in grouped]
    box_labels = [str(label) for label, _ in grouped]
    if box_values:
        figure, axis = plt.subplots()
        axis.boxplot(box_values, tick_labels=box_labels)
        axis.set_ylabel(box_numeric)
        axis.set_title(f"{box_numeric} by {box_category}")
        axis.tick_params(axis="x", labelrotation=30)
        st.pyplot(figure)
        plt.close(figure)

st.subheader("Correlation")
method = st.selectbox("Correlation method", ["pearson", "spearman"])
threshold = st.slider("Strong-correlation threshold (absolute r)", 0.1, 1.0, 0.1, 0.05)
correlations = _cached_correlations(frame, method)
if correlations.empty:
    st.info("At least one numeric column is needed for a correlation heatmap.")
else:
    if len(correlations.columns) > 40:
        st.caption("The heatmap shows the first 40 numeric columns. Strong pairs use all numeric columns.")
    heatmap = filter_correlation_matrix(correlations.iloc[:40, :40], threshold)
    st.caption("Cells with an absolute correlation below the threshold are muted; their correlation values are unchanged.")
    color_map = LinearSegmentedColormap.from_list(
        "ku_correlation", [KU_BLUE, WHITE, CRIMSON]
    ).with_extremes(bad=LIGHT_BLUE_GREY)
    figure, axis = plt.subplots(figsize=(max(6, len(heatmap.columns) * 0.35), max(4, len(heatmap) * 0.3)))
    image = axis.imshow(heatmap, vmin=-1, vmax=1, cmap=color_map, aspect="auto")
    axis.set_xticks(range(len(heatmap.columns)), labels=heatmap.columns, rotation=90)
    axis.set_yticks(range(len(heatmap.index)), labels=heatmap.index)
    figure.colorbar(image, ax=axis, label=f"{method.title()} correlation")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    pair_frame = frame.drop(columns=[target]) if target and target in frame.columns else frame
    pairs = _cached_pairs(pair_frame, threshold, method)
    st.caption(f"Threshold: |r| ≥ {threshold:.2f}. {len(pairs)} feature pair(s) meet this cutoff.")
    if pairs.empty:
        st.caption("No feature pairs meet this threshold.")
    else:
        st.dataframe(format_dataframe(pairs, {"Correlation": 3}), hide_index=True, use_container_width=True)
        st.info("Strong feature correlations can make it difficult to separate each predictor's contribution (multicollinearity).")

st.subheader("Outlier overview")
outliers = _cached_outliers(frame)
if outliers.empty:
    st.info("No numeric columns are available for the 1.5 × IQR outlier overview.")
else:
    st.dataframe(format_dataframe(outliers, {"Outlier %": 1}), hide_index=True, use_container_width=True)

if target and target in frame.columns:
    st.subheader("Target-aware views")
    if problem_type == "classification":
        st.markdown("**Class balance**")
        st.bar_chart(frame[target].value_counts(dropna=False))
    elif problem_type == "regression":
        st.markdown("**Target distribution**")
        st.line_chart(frame[target].dropna().value_counts().sort_index())
        analysis_frame = encode_categorical_features(frame, target=target)
        feature_list = [column for column in get_features() if column in analysis_frame.columns]
        if not feature_list:
            feature_list = [column for column in analysis_frame.select_dtypes(include="number").columns
                            if column != target]
        feature_corr = target_correlations(analysis_frame, target, feature_list)
        st.markdown("**Feature correlation with target**")
        if feature_corr.empty:
            st.caption("No numeric features are available for target correlations.")
        else:
            st.dataframe(format_dataframe(feature_corr.rename_axis("Feature").reset_index(), {"Correlation": 3}), hide_index=True)

with st.expander("What to look for"):
    st.write("Look for skewed distributions, isolated outliers, class imbalance, and relationships that curve or change spread. Strong correlations between predictors can make coefficient-based explanations less stable. These patterns are clues to investigate, not proof of cause and effect.")
