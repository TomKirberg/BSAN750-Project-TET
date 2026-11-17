"""Step 4: describe a task and create reproducible data splits."""

import streamlit as st

from src.splitting import split_data
from src.state import DEFAULT_SEED, get_problem_type, get_working_df, set_problem_setup, set_split
from src.ui import learn_box, page_header

page_header("Problem Description & Split", 4)
learn_box("Why do we split the data?", "Training data fits a model, validation data helps compare choices, and test data gives a final check on data the model did not use. Keeping these roles separate helps estimate how well a model may generalize.")
frame = get_working_df()
if frame is None:
    st.info("Upload a dataset in step 1 to continue.")
    st.stop()
columns = list(frame.columns)
problem = st.selectbox("Problem type", ["regression", "classification", "clustering"],
                       index=["regression", "classification", "clustering"].index(get_problem_type() or "regression"))
suggestion = "Clustering has no target."
if columns:
    candidate = frame[columns[-1]]
    suggestion = ("Suggested: regression for a numeric column with many distinct values." if
                  pd_numeric(candidate) and candidate.nunique() > 10 else "Suggested: classification for a text column or one with few distinct values.")
st.caption(suggestion)
if problem == "clustering":
    target = None
    features = st.multiselect("Features", columns, default=columns)
    set_problem_setup(problem, target, features)
    if st.button("Save clustering setup"):
        set_split(None, {"seed": DEFAULT_SEED, "stratified": False})
        st.success("Clustering setup saved. No train/validation/test split is needed.")
else:
    target = st.selectbox("Target", columns)
    features = st.multiselect("Features", [col for col in columns if col != target], default=[col for col in columns if col != target])
    set_problem_setup(problem, target, features)
    val_pct = st.slider("Validation proportion (%)", 0, 40, 20)
    test_pct = st.slider("Test proportion (%)", 10, 40, 20)
    seed = st.number_input("Random seed", min_value=0, value=DEFAULT_SEED, step=1)
    stratified = st.checkbox("Stratify classification split", value=(problem == "classification")) if problem == "classification" else False
    if st.button("Create split"):
        selected = frame[features + [target]]
        if selected.isna().any().any():
            st.error("Selected columns contain missing values. Handle this in step 2 before splitting.")
        elif not all(pd_numeric(selected[col]) for col in selected.columns):
            st.error("Selected columns contain non-numeric values. Handle this in step 2 before splitting.")
        else:
            try:
                bundle, parameters = split_data(frame, features, target, problem, val_pct / 100, test_pct / 100, int(seed), stratified)
                set_split(bundle, parameters)
                st.success("Data split created.")
                st.write({key: len(value) if value is not None else 0 for key, value in bundle.items() if key.startswith("X_")})
                if problem == "classification":
                    st.write("Training class distribution")
                    st.dataframe(bundle["y_train"].value_counts().rename("count"))
                else:
                    st.write("Training target summary")
                    st.dataframe(bundle["y_train"].describe())
            except ValueError as exc:
                if stratified:
                    st.warning("Stratified splitting was not possible because a class is too small. Try disabling stratification or adjust the split proportions.")
                else:
                    st.error(str(exc))


def pd_numeric(series):
    """Return whether a pandas series has numeric values."""
    import pandas as pd
    return pd.api.types.is_numeric_dtype(series)
