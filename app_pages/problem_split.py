"""Step 4: describe a task and create reproducible data splits."""

import streamlit as st
import pandas as pd

from src.formatting import format_dataframe
from src.splitting import (encode_categorical_features, split_data,
                           validate_problem_data)
from src.state import (
    DEFAULT_SEED, consume_problem_type_change_notice, get_features,
    get_problem_type, get_target, get_working_df, set_problem_setup, set_split,
)
from src.ui import learn_box, page_header

page_header("Problem Description & Split", 4)
learn_box("Why do we split the data?", "Training data fits a model, validation data helps compare choices, and test data gives a final check on data the model did not use. Keeping these roles separate helps estimate how well a model may generalize.")
frame = get_working_df()
if frame is None:
    st.info("Upload a dataset in step 1 to continue.")
    st.stop()
if consume_problem_type_change_notice():
    st.warning("The problem type changed, so the split and saved model results were cleared.")
columns = list(frame.columns)
problem_options = ["Choose a problem type...", "regression", "classification", "clustering"]
stored_problem = get_problem_type()
problem_index = problem_options.index(stored_problem) if stored_problem else 0
problem_choice = st.selectbox("Problem type", problem_options, index=problem_index)
if problem_choice == "Choose a problem type...":
    st.info("Choose a problem type to unlock its methods and create a split.")
    st.stop()
problem = problem_choice
suggestion = "Clustering has no target."
if columns:
    candidate = frame[columns[-1]]
    suggestion = ("Suggested: regression for a numeric column with many distinct values." if
                  pd.api.types.is_numeric_dtype(candidate) and candidate.nunique() > 10 else "Suggested: classification for a text column or one with few distinct values.")
st.caption(suggestion)
if problem == "clustering":
    target = None
    model_frame = encode_categorical_features(frame)
    feature_options = list(model_frame.select_dtypes(include="number").columns)
    saved_features = [column for column in get_features() if column in feature_options]
    default_features = saved_features or feature_options
    st.caption("Categorical features are one-hot encoded automatically.")
    features = st.multiselect("Features", feature_options, default=default_features)
    validation = validate_problem_data(model_frame, features, target, problem)
    old_problem = get_problem_type()
    if (old_problem != problem or get_target() != target
            or get_features() != validation.features):
        set_problem_setup(problem, target, validation.features)
        if old_problem != problem:
            st.rerun()
    if st.button("Save clustering setup"):
        for warning in validation.warnings:
            st.warning(warning)
        if validation.is_valid:
            set_problem_setup(problem, target, validation.features)
            set_split(None, {"seed": DEFAULT_SEED, "stratified": False})
            st.success("Clustering setup saved. No train/validation/test split is needed.")
        else:
            for error in validation.errors:
                st.error(error)
else:
    saved_target = get_target()
    target_index = columns.index(saved_target) if saved_target in columns else 0
    target = st.selectbox("Target", columns, index=target_index)
    model_frame = encode_categorical_features(frame, target=target)
    feature_options = [column for column in model_frame.select_dtypes(include="number").columns
                       if column != target]
    saved_features = [column for column in get_features() if column in feature_options]
    previous_target_features = []
    if saved_target and saved_target != target:
        if saved_target in feature_options:
            previous_target_features.append(saved_target)
        else:
            previous_target_features.extend(
                column for column in feature_options
                if column.startswith(f"{saved_target}_")
            )
    default_features = list(dict.fromkeys([*saved_features, *previous_target_features]))
    if not default_features:
        default_features = feature_options
    feature_widget_key = "problem_split_features"
    if saved_target and saved_target != target:
        st.session_state[feature_widget_key] = default_features
        st.caption(f"The previous target, {saved_target}, is now included among the features.")
    elif feature_widget_key not in st.session_state:
        st.session_state[feature_widget_key] = default_features
    st.caption("Categorical features are one-hot encoded automatically; the target labels are preserved.")
    features = st.multiselect("Features", feature_options, default=default_features,
                              key=feature_widget_key)
    validation = validate_problem_data(model_frame, features, target, problem)
    for warning in validation.warnings:
        st.warning(warning)
    old_problem = get_problem_type()
    if (old_problem != problem or get_target() != target
            or get_features() != validation.features):
        set_problem_setup(problem, target, validation.features)
        if old_problem != problem:
            st.rerun()
    val_pct = st.slider("Validation proportion (%)", 0, 40, 20)
    test_pct = st.slider("Test proportion (%)", 10, 40, 20)
    seed = st.number_input("Random seed", min_value=0, value=DEFAULT_SEED, step=1)
    stratified = st.checkbox("Stratify classification split", value=(problem == "classification")) if problem == "classification" else False
    if st.button("Create split"):
        if not validation.is_valid:
            for error in validation.errors:
                st.error(error)
        else:
            try:
                bundle, parameters = split_data(model_frame, validation.features, target, problem, val_pct / 100, test_pct / 100, int(seed), stratified)
                set_split(bundle, parameters)
                st.success("Data split created.")
                st.write({key: len(value) if value is not None else 0 for key, value in bundle.items() if key.startswith("X_")})
                if problem == "classification":
                    st.write("Training class distribution")
                    st.dataframe(bundle["y_train"].value_counts().rename("count"))
                else:
                    st.write("Training target summary")
                    st.dataframe(format_dataframe(bundle["y_train"].describe().to_frame("Value")))
            except ValueError as exc:
                if stratified:
                    st.warning("Stratified splitting was not possible because a class is too small. Try disabling stratification or adjust the split proportions.")
                else:
                    st.error(str(exc))
