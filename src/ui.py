"""Shared page layout helpers."""

import streamlit as st

from src.registry import get_step_neighbors
from src.theme import DARK_CRIMSON


def render_step_nav(current_step: int | None) -> None:
    """Render light previous/next links for the current workflow position."""
    previous, following = get_step_neighbors(current_step)
    previous_column, next_column = st.columns(2)
    with previous_column:
        if previous is not None:
            st.page_link(previous.page_file, label=f"← {previous.link_label}")
    with next_column:
        if following is not None:
            st.page_link(following.page_file, label=f"{following.link_label} →")


def page_header(title: str, step: int | None = None) -> None:
    """Render a consistent page title."""
    if step is None:
        st.title(title)
        return
    st.markdown(
        f'<div class="ku-page-step" style="color:{DARK_CRIMSON}">Step {step}</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    render_step_nav(step)


def learn_box(title: str, text: str) -> None:
    """Render a short expandable learning note."""
    with st.expander(f"Learn: {title}", icon=":material/lightbulb:"):
        st.markdown(f'<div class="ku-learn-box">{text}</div>', unsafe_allow_html=True)
