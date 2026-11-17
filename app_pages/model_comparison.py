"""Step 9 placeholder: compare model outcomes."""

import streamlit as st
from src.results import get_results
from src.state import get_problem_type, require_data
from src.ui import learn_box, page_header

page_header("Model Comparison & Results", 9)
learn_box("How should models be compared?", "Compare methods using the same task and evaluation split, then consider practical limitations as well as metric values.")
require_data()
results = get_results(get_problem_type())
if results: st.write([result.method_name for result in results])
else: st.info("This module is not implemented yet. Owner: TBD.")
