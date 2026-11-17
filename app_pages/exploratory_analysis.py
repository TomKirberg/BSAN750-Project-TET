"""Step 3 placeholder: exploratory data analysis."""

import streamlit as st
from src.state import require_data
from src.ui import learn_box, page_header

page_header("Exploratory Analysis", 3)
learn_box("What is exploratory analysis?", "Summaries and visual checks help reveal distributions, relationships, and data quality issues.")
require_data()
st.info("This module is not implemented yet. Owner: TBD.")
