"""Step 1: load a local dataset or an included sample."""

import streamlit as st

from src.data_loading import DataLoadError, read_dataset, sample_dataset
from src.state import set_dataset
from src.ui import learn_box, page_header

page_header("Data Upload", 1)
learn_box("What does a good dataset look like?", "A useful dataset has clearly named columns, one row per observation, consistent units, and values that match their meaning. Missing or unusual values can be reviewed in step 3.")
upload_tab, sample_tab = st.tabs(["Upload a file", "Try a sample dataset"])
with upload_tab:
    uploaded = st.file_uploader("Choose a CSV or Excel (.xlsx) file", type=["csv", "xlsx"])
    if uploaded is not None:
        try:
            frame, details = read_dataset(uploaded.name, uploaded.getvalue())
            set_dataset(uploaded.name, frame)
            st.success(f"Loaded {uploaded.name}. Delimiter: {details['delimiter']}; encoding: {details['encoding']}.")
            st.write(f"Rows: {len(frame)} · Columns: {len(frame.columns)} · File type: {details['file_type']}")
            st.dataframe(frame.head(10), use_container_width=True)
        except DataLoadError as exc:
            st.error(str(exc))
with sample_tab:
    sample_name = st.selectbox("Sample dataset", ["Iris", "Diabetes", "Breast Cancer Wisconsin"])
    if st.button("Load sample dataset"):
        frame, label = sample_dataset(sample_name)
        set_dataset(label, frame)
        st.success(f"Loaded {label}.")
        st.write(f"Rows: {len(frame)} · Columns: {len(frame.columns)} · File type: Built-in sample")
        st.dataframe(frame.head(10), use_container_width=True)
