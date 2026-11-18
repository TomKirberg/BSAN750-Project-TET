"""Streamlit entry point for the ML Learning App."""

from html import escape

import streamlit as st

from src.registry import MODULES
from src.state import get_dataset_name, get_problem_type, get_working_df, initialize_state
from src.theme import apply_theme
from src.ui import render_step_nav

st.set_page_config(page_title="ML Learning App", layout="wide")
apply_theme()
initialize_state()

home_page = st.Page("app_pages/home.py", title="Home", default=True, url_path="home")
pages_by_group: dict[str, list[st.Page]] = {"": [home_page]}
for module in MODULES:
    pages_by_group.setdefault(module.group, []).append(
        st.Page(module.page_file, title=module.title, url_path=module.slug)
    )
navigation = st.navigation(pages_by_group, position="top")
current_step = next((module.step for module in MODULES
                     if module.title == navigation.title), None)

st.markdown('<div class="ku-header-line"></div>', unsafe_allow_html=True)
status_slot = st.empty()


def render_dataset_status() -> None:
    """Render a compact status bar using the state after the active page runs."""
    frame = get_working_df()
    name = get_dataset_name()
    if frame is None:
        status = "No dataset yet. Start with Data Upload."
    else:
        details = [
            f"{escape(name or 'Dataset')} · {frame.shape[0]} rows × {frame.shape[1]} columns"
        ]
        problem_type = get_problem_type()
        target = st.session_state.get("target")
        if problem_type:
            details.append(f"Problem: {escape(problem_type.title())}")
        if target:
            details.append(f"Target: {escape(str(target))}")
        status = "<strong>Current dataset</strong> · " + " · ".join(details)
    with status_slot:
        st.markdown(f'<div class="ku-status-bar">{status}</div>', unsafe_allow_html=True)

try:
    navigation.run()
finally:
    render_step_nav(current_step)
    render_dataset_status()
