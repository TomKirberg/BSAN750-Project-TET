"""Shared page layout helpers."""

import streamlit as st


def page_header(title: str, step: int | None = None) -> None:
    """Render a consistent page title."""
    st.title(f"Step {step}: {title}" if step is not None else title)


def learn_box(title: str, text: str) -> None:
    """Render a short expandable learning note."""
    with st.expander(f"Learn: {title}"):
        st.write(text)
