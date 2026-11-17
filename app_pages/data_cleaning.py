"""Step 2 placeholder: inspection and cleaning.

Finished module layout: 1) Explanation in learn box, 2) Settings, 3) Train/apply
cleaning choices, 4) Results, 5) Interpretation and warnings. Preserve raw_df.
"""

import streamlit as st
from src.state import require_data
from src.ui import learn_box, page_header

page_header("Data Cleaning & Inspection", 2)
learn_box("Why inspect data?", "Check column types, missing values, and unusual values before analysis.")
require_data()
st.info("This module is not implemented yet. Owner: TBD.")
