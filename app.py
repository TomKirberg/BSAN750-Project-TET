"""Streamlit entry point for the ML Learning App."""

import streamlit as st

from src.registry import MODULES
from src.state import get_dataset_name, get_working_df, initialize_state

st.set_page_config(page_title="ML Learning App", page_icon="📘", layout="wide")
initialize_state()

pages = [st.Page("app_pages/home.py", title="Home", default=True, url_path="home")]
pages.extend(st.Page(module.page_file, title=module.title, url_path=module.slug)
             for module in MODULES)
navigation = st.navigation(pages)

with st.sidebar:
    st.subheader("Current dataset")
    frame = get_working_df()
    name = get_dataset_name()
    if frame is None:
        st.info("None yet. Start with step 1.")
    else:
        st.write(name or "Dataset")
        st.caption(f"{frame.shape[0]} rows × {frame.shape[1]} columns")

navigation.run()
