"""Step 8: cluster observations with K-Means."""

import pandas as pd
import streamlit as st

from src.formatting import format_dataframe
from src.kmeans import fit_kmeans
from src.results import ModelResult, get_results, register_result
from src.splitting import encode_categorical_features
from src.state import get_features, get_problem_type, require_data
from src.ui import learn_box, page_header

page_header("K-Means Clustering", 8)
learn_box("How does K-Means work?", "K-Means assigns each observation to a nearby centroid and updates centroids iteratively. Standardization is useful when features use different units; because clustering has no held-out split, scaling is fitted on the full working data.")
raw_frame = require_data()
if get_problem_type() != "clustering":
    st.info("K-Means supports clustering. Choose clustering in step 4.")
    st.stop()
if raw_frame is None:
    st.stop()
frame = encode_categorical_features(raw_frame)
feature_options = list(frame.select_dtypes(include="number").columns)
saved_features = [column for column in get_features() if column in feature_options]
features = st.multiselect("Features", feature_options, default=saved_features or feature_options)
st.subheader("Settings")
left, middle, right = st.columns(3)
k = left.number_input("Number of clusters (k)", min_value=1, max_value=max(1, len(frame) - 1), value=min(3, max(1, len(frame) - 1)))
standardize = middle.checkbox("Standardize features", value=True)
seed = right.number_input("Random seed", min_value=0, value=42, step=1)
n_init = st.number_input("n_init (initializations)", min_value=1, value=10, step=1)
references = [None, *[column for column in frame.columns if column not in features]]
reference = st.selectbox("Optional reference label", references, format_func=lambda value: "None" if value is None else str(value))
settings = {"k": int(k), "standardize": standardize, "seed": int(seed), "n_init": int(n_init), "features": features, "reference": reference}
previous = next((item for item in get_results("clustering") if item.method_name == "K-Means"), None)
if st.button("Fit clusters", type="primary"):
    try:
        outcome = fit_kmeans(frame, features, int(k), standardize, int(seed), int(n_init), reference)
        register_result(ModelResult("K-Means Clustering", "clustering", None, features, settings,
                                    outcome.metrics, tables=outcome.tables, figures=outcome.plots,
                                    notes=outcome.notes))
        st.success("K-Means fitted to the working data.")
        previous = get_results("clustering")[-1]
    except (ValueError, TypeError) as exc:
        st.error(f"Clustering could not be fitted: {exc}")
if previous is None:
    st.info("Choose features and settings, then select Fit clusters.")
    st.stop()
st.subheader("Results")
st.dataframe(format_dataframe(pd.DataFrame([{"Inertia": previous.metrics["train"]["inertia"],
                                  "Silhouette": previous.metrics["train"]["silhouette"]}]),
                              {"Inertia": 2}), hide_index=True, use_container_width=True)
for key, title in (("sizes", "Cluster sizes"), ("centers", "Cluster centers in original units"), ("means", "Feature means by cluster")):
    st.markdown(f"**{title}**")
    st.dataframe(format_dataframe(previous.tables[key], {"inertia": 2}), use_container_width=True)
selection = previous.tables["selection"].set_index("k")
st.markdown("**Elbow plot: inertia by k**")
st.line_chart(selection["inertia"])
st.markdown("**Silhouette score by k**")
st.line_chart(selection["silhouette"])
st.caption(previous.figures["scatter_caption"])
st.scatter_chart(previous.figures["scatter"].head(5000), x="Component 1", y="Component 2", color="Cluster")
if "reference" in previous.tables:
    st.markdown("**Clusters versus reference labels**")
    st.dataframe(format_dataframe(previous.tables["reference"]), use_container_width=True)
st.subheader("Interpretation and warnings")
for note in previous.notes:
    st.warning(note) if note.startswith("Warning:") else st.write(note)
