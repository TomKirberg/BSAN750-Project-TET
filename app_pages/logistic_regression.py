"""Step 6 placeholder; based on Lab 4.

Finished layout: 1) Explanation, 2) Settings, 3) Train, 4) Results,
5) Interpretation and warnings. Report classification metrics by split.
"""

import streamlit as st
from src.state import require_data, require_split, get_problem_type
from src.ui import learn_box, page_header

page_header("Logistic Regression", 6)
learn_box("How does logistic regression work?", "It estimates class probabilities from a linear combination of input features.")
require_data()
require_split()
if get_problem_type() != "classification": st.info("This method supports classification problems. Choose classification in step 4.")
else: st.info("This module is not implemented yet. Owner: TBD. Based on Lab 4.")
