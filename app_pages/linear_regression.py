"""Step 5 placeholder; based on Lab 3.

Finished layout: 1) Explanation, 2) Settings, 3) Train, 4) Results,
5) Interpretation and warnings. Report regression metrics by split.
"""

import streamlit as st
from src.state import require_data, require_split, get_problem_type
from src.ui import learn_box, page_header

page_header("Linear Regression", 5)
learn_box("How does linear regression work?", "It estimates a linear relationship between input features and a numeric outcome.")
require_data()
require_split()
if get_problem_type() != "regression": st.info("This method supports regression problems. Choose regression in step 4.")
else: st.info("This module is not implemented yet. Owner: TBD. Based on Lab 3.")
