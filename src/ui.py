"""Shared page layout helpers."""

import streamlit as st

from src.registry import get_step_neighbors
from src.state import get_problem_type
from src.theme import DARK_CRIMSON


def render_step_nav(current_step: int | None) -> None:
    """Render fixed side tabs linking to adjacent visible workflow steps."""
    previous, following = get_step_neighbors(current_step, get_problem_type())
    if previous is not None:
        with st.container(key="previous-step-nav"):
            previous_label = "Home" if previous.step is None else f"Step {previous.step}"
            st.page_link(
                previous.page_file,
                label=previous_label,
                icon=":material/chevron_left:",
                help=previous.title,
            )
    if following is not None:
        with st.container(key="next-step-nav"):
            st.page_link(
                following.page_file,
                label=f"Step {following.step}",
                icon=":material/chevron_right:",
                help=following.title,
            )


def page_header(title: str, step: int | None = None) -> None:
    """Render a consistent page title."""
    if step is not None:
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


def render_model_notes(notes: list[object] | None) -> None:
    """Render concise model notes while excluding API/debug documentation."""
    if isinstance(notes, str):
        notes = [notes]
    debug_markers = ("DeltaGenerator", "LockedCursor", "root_container:",
                     "altair_chart method", "area_chart method")
    for note in notes or []:
        if not isinstance(note, str) or len(note) > 800:
            continue
        if any(marker in note for marker in debug_markers):
            continue
        st.warning(note) if note.startswith("Warning:") else st.write(note)
