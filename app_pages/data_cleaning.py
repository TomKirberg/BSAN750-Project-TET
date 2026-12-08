"""Step 3: inspect and clean the working dataset without changing raw data."""

import streamlit as st

from src.formatting import format_dataframe
from src.cleaning import (
    convert_column, drop_columns, drop_duplicate_rows, handle_missing,
    inspect_frame, one_hot_encode,
)
from src.state import (
    add_cleaning_log, get_cleaning_log, get_raw_df, get_target, require_data,
    set_working_df,
)
from src.ui import learn_box, page_header

page_header("Data Cleaning & Inspection", 3)
learn_box(
    "Why inspect data, and why not scale it here?",
    "Inspection helps catch missing values, duplicates, and mismatched column types before modeling. We do not scale or standardize in this step because fitting a scaler using the full dataset would leak information from the test data. Methods that need scaling (such as k-NN, K-Means, and Ridge/LASSO) should fit it on training data only, then apply it to validation and test data.",
)
frame = require_data()
report = inspect_frame(frame)
st.subheader("Inspection")
st.write(f"Shape: {report['shape'][0]} rows × {report['shape'][1]} columns")
st.write(f"Duplicate rows: {report['duplicate_rows']}")
st.write(f"Constant columns: {', '.join(report['constant_columns']) if report['constant_columns'] else 'None found'}")
st.dataframe(format_dataframe(report["columns"]), hide_index=True, use_container_width=True)
if not report["numeric_summary"].empty:
    st.markdown("**Numeric summary**")
    st.dataframe(format_dataframe(report["numeric_summary"]), use_container_width=True)
if report["categorical_summary"]:
    st.markdown("**Categorical top values**")
    for column, values in report["categorical_summary"].items():
        st.caption(column)
        st.dataframe(values.rename("count").to_frame(), use_container_width=True)
if report["hints"]:
    st.markdown("**Type hints**")
    for hint in report["hints"]:
        st.write(f"- {hint}")

st.subheader("Settings")
action = st.selectbox("Cleaning action", [
    "Change column type", "Drop columns", "Drop duplicate rows",
    "Handle missing values", "One-hot encode",
])
preview = frame.copy(deep=True)
log_message = ""
why = ""
invalid_count = 0
try:
    if action == "Change column type":
        column = st.selectbox("Column", list(frame.columns), key="clean_type_column")
        target_type = st.selectbox("New type", ["numeric", "category", "text"])
        why = "Use a consistent type so later analysis and methods interpret each value correctly."
        preview, invalid_count = convert_column(frame, column, target_type)
        log_message = f"Changed {column} to {target_type}; {invalid_count} values became missing."
    elif action == "Drop columns":
        columns = st.multiselect("Columns to drop", list(frame.columns))
        why = "Remove columns that are irrelevant, duplicated, or identifiers that should not be modeled."
        preview = drop_columns(frame, columns)
        log_message = f"Dropped columns: {', '.join(columns) if columns else 'none selected'}."
    elif action == "Drop duplicate rows":
        why = "Duplicate observations can give repeated records extra influence in summaries and models."
        preview = drop_duplicate_rows(frame)
        log_message = f"Dropped {len(frame) - len(preview)} duplicate rows."
    elif action == "Handle missing values":
        column = st.selectbox("Column with missing values", list(frame.columns), key="missing_column")
        method = st.selectbox("How to handle missing values", [
            "drop rows", "mean", "median", "most frequent", "constant", "drop column",
        ])
        constant = st.text_input("Constant value", value="0") if method == "constant" else None
        why = "Choose a handling rule that fits the column meaning and the amount of missing data."
        preview = handle_missing(frame, column, method, constant)
        log_message = f"Handled missing values in {column} using {method}."
    else:
        categorical_columns = list(
            frame.select_dtypes(include=["object", "category", "string"]).columns
        )
        target_column = get_target()
        default_columns = (
            [column for column in categorical_columns if column != target_column]
            if target_column in frame.columns else []
        )
        columns = st.multiselect(
            "Categorical feature columns to encode",
            categorical_columns,
            default=default_columns,
        )
        if target_column in categorical_columns:
            st.caption(f"The selected target, {target_column}, is kept as class labels and is not encoded.")
        elif categorical_columns:
            st.info("Choose the target in step 4 first to automatically keep it out of the encoding selection.")
        drop_first = st.checkbox("Drop the first level", value=False)
        why = "Convert selected categories into numeric indicator columns for methods that require numeric features."
        preview = one_hot_encode(frame, columns, drop_first)
        log_message = f"One-hot encoded: {', '.join(columns) if columns else 'none selected'}."
except (ValueError, KeyError, TypeError) as exc:
    st.error(f"This action could not be previewed: {exc}")
    preview = None

st.caption(f"Why: {why}")
if action == "Change column type" and preview is not None:
    st.info(f"{invalid_count} non-missing value(s) would become missing during this conversion.")
if preview is not None:
    st.subheader("Results preview")
    st.write(f"Before: {frame.shape[0]} rows × {frame.shape[1]} columns · After: {preview.shape[0]} rows × {preview.shape[1]} columns")
    before_column, after_column = st.columns(2)
    with before_column:
        st.markdown("**Before (first 10 rows)**")
        st.dataframe(frame.head(10), use_container_width=True)
    with after_column:
        st.markdown("**Preview (first 10 rows)**")
        st.dataframe(preview.head(10), use_container_width=True)
    st.warning("Applying this action replaces the working data and resets the problem setup, split, and model results.")
    if st.button("Apply cleaning action", type="primary"):
        set_working_df(preview)
        add_cleaning_log(log_message)
        st.success("Cleaning action applied to the working dataset.")
st.subheader("Interpretation and warnings")
st.caption("Review the preview for unintended missing values or dropped information before applying a change. The original raw dataset remains unchanged.")

with st.expander("Cleaning operation log"):
    log = get_cleaning_log()
    if log:
        for item in log:
            st.write(f"- {item}")
    else:
        st.caption("No cleaning actions have been applied to this dataset yet.")

raw_frame = get_raw_df()
if raw_frame is not None:
    st.warning("Resetting restores the raw dataset and clears the problem setup, split, and model results.")
    if st.button("Reset to raw data"):
        set_working_df(raw_frame)
        add_cleaning_log("Reset working data to the original raw dataset.")
        st.success("Working data reset to raw data.")
