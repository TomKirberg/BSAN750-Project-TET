"""Typed helpers for the Streamlit session state contract."""

from typing import Any

import pandas as pd
import streamlit as st

DEFAULT_SEED = 42
STATE_DEFAULTS: dict[str, Any] = {
    "dataset_name": None, "raw_df": None, "working_df": None,
    "problem_type": None, "target": None, "features": [], "split": None,
    "results": [], "split_parameters": None, "cleaning_log": [],
    "problem_type_change_notice": False,
}


def initialize_state() -> None:
    """Populate missing shared-state values."""
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (list, dict)) else value


def set_dataset(name: str, frame: pd.DataFrame) -> None:
    """Store an immutable raw copy and reset all downstream work."""
    initialize_state()
    st.session_state.dataset_name = name
    st.session_state.raw_df = frame.copy(deep=True)
    st.session_state.working_df = frame.copy(deep=True)
    st.session_state.cleaning_log = []
    reset_downstream()


def set_working_df(frame: pd.DataFrame) -> None:
    """Replace the working copy and clear dependent work."""
    st.session_state.working_df = frame.copy(deep=True)
    reset_downstream()


def reset_downstream() -> None:
    """Clear problem setup, split, and model results."""
    st.session_state.problem_type = None
    st.session_state.target = None
    st.session_state.features = []
    st.session_state.split = None
    st.session_state.split_parameters = None
    st.session_state.results = []
    st.session_state.problem_type_change_notice = False


def get_dataset_name() -> str | None:
    """Return the active dataset label."""
    return st.session_state.get("dataset_name")


def get_raw_df() -> pd.DataFrame | None:
    """Return the original uploaded frame."""
    return st.session_state.get("raw_df")


def get_working_df() -> pd.DataFrame | None:
    """Return the frame used by later steps."""
    return st.session_state.get("working_df")


def get_problem_type() -> str | None:
    """Return the selected problem type."""
    return st.session_state.get("problem_type")


def get_target() -> str | None:
    """Return the selected outcome column, if any."""
    return st.session_state.get("target")


def get_features() -> list[str]:
    """Return the selected feature columns."""
    return list(st.session_state.get("features", []))


def get_cleaning_log() -> list[str]:
    """Return a copy of the current dataset's cleaning operation log."""
    return list(st.session_state.get("cleaning_log", []))


def add_cleaning_log(entry: str) -> None:
    """Append a cleaning operation to the current dataset's log."""
    initialize_state()
    st.session_state.cleaning_log = [*get_cleaning_log(), entry]


def set_problem_setup(problem_type: str, target: str | None, features: list[str]) -> None:
    """Store the task setup and reset dependent state when it changes."""
    previous_problem_type = st.session_state.get("problem_type")
    problem_type_changed = previous_problem_type != problem_type
    st.session_state.problem_type = problem_type
    st.session_state.target = target
    st.session_state.features = list(features)
    st.session_state.split = None
    st.session_state.split_parameters = None
    if problem_type_changed:
        st.session_state.results = []
        st.session_state.problem_type_change_notice = previous_problem_type is not None


def consume_problem_type_change_notice() -> bool:
    """Return and clear the one-time notice for a changed problem type."""
    initialize_state()
    notice = bool(st.session_state.problem_type_change_notice)
    st.session_state.problem_type_change_notice = False
    return notice


def get_split() -> dict[str, Any] | None:
    """Return the active split bundle."""
    return st.session_state.get("split")


def get_split_parameters() -> dict[str, Any] | None:
    """Return the parameters used to create the active split."""
    parameters = st.session_state.get("split_parameters")
    return dict(parameters) if parameters is not None else None


def set_split(split: dict[str, Any], parameters: dict[str, Any]) -> None:
    """Save split data and its configuration."""
    st.session_state.split = split
    st.session_state.split_parameters = parameters


def require_data() -> pd.DataFrame | None:
    """Stop a page with a friendly message when no data is loaded."""
    frame = get_working_df()
    if frame is None:
        st.info("Upload a dataset in step 1 to continue.")
        st.stop()
    return frame


def require_split() -> dict[str, Any] | None:
    """Stop a page when problem setup or a split is missing."""
    if get_problem_type() == "clustering":
        return None
    split = get_split()
    if split is None:
        st.info("Complete problem setup and the data split in step 4 to continue.")
        st.stop()
    return split
