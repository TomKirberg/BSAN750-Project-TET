"""Step 7 placeholder; based on Lab 2.

Finished layout: 1) Explanation, 2) Settings, 3) Train, 4) Results,
5) Interpretation and warnings. Support regression and classification.
"""

import streamlit as st
from src.state import require_data, require_split, get_problem_type
from src.ui import learn_box, page_header

page_header("k-Nearest Neighbors", 7)
learn_box("How does k-NN work?", "It predicts from the outcomes of nearby training observations; distance and feature scale matter.")
require_data()
require_split()
if get_problem_type() not in ("regression", "classification"): st.info("k-NN supports regression and classification. Choose one in step 4.")
else: st.info("This module is not implemented yet. Owner: TBD. Based on Lab 2.")
