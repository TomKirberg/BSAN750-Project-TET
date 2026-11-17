"""Home page with workflow overview."""

import streamlit as st

from src.registry import MODULES
from src.ui import page_header

page_header("ML Learning App")
st.write("Learn how machine learning methods work by applying them step by step to one dataset.")
st.subheader("Workflow")
st.dataframe([{"Step": module.step, "Module": module.title, "What it does": module.description,
               "Status": module.status, "Owner": module.owner} for module in MODULES], hide_index=True, use_container_width=True)
