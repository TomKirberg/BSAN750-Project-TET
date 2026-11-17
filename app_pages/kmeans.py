"""Step 8 placeholder; based on Lab 2.

Finished layout: 1) Explanation, 2) Settings, 3) Train, 4) Results,
5) Interpretation and warnings. Report inertia and silhouette where defined.
"""

import streamlit as st
from src.state import require_data, get_problem_type
from src.ui import learn_box, page_header

page_header("K-Means Clustering", 8)
learn_box("How does K-Means work?", "K-Means assigns observations to nearby cluster centers and updates those centers iteratively.")
require_data()
if get_problem_type() not in (None, "clustering"): st.info("K-Means supports clustering. Choose clustering in step 4.")
else: st.info("This module is not implemented yet. Owner: TBD. Based on Lab 2.")
