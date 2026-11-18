"""Home page with workflow overview."""

import streamlit as st

from src.registry import MODULES
from src.theme import DARK_TEXT, MUTED_TEXT
from src.ui import render_step_nav

st.markdown(
    '<section class="ku-hero"><h1>ML Learning App</h1>'
    '<p>Learn how machine learning methods work by applying them step by step to one dataset.</p></section>',
    unsafe_allow_html=True,
)
render_step_nav(None)
upload_page = next(module for module in MODULES if module.title == "Data Upload")
if st.button("Start with Data Upload", type="primary"):
    st.switch_page(upload_page.page_file)

group_order = ("Data", "Methods", "Results")
for group in group_order:
    group_modules = [module for module in MODULES if module.group == group]
    if not group_modules:
        continue
    st.subheader(group)
    for offset in range(0, len(group_modules), 3):
        columns = st.columns(3)
        for column, module in zip(columns, group_modules[offset:offset + 3]):
            ready = module.status.lower() in {"working", "ready"}
            status_label = "Ready" if ready else "Planned"
            status_class = "ku-pill-ready" if ready else "ku-pill-planned"
            text_color = DARK_TEXT if ready else MUTED_TEXT
            with column:
                with st.container(border=True):
                    st.markdown(f'<span class="ku-step-badge">Step {module.step}</span>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ku-card-title" style="color:{text_color}">{module.title}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ku-card-description">{module.description}</div>', unsafe_allow_html=True)
                    st.markdown(f'<span class="ku-pill {status_class}">{status_label}</span>', unsafe_allow_html=True)
                    st.caption(f"Owner: {module.owner}")
                    supported = ", ".join(item.title() for item in module.problem_types)
                    st.caption(f"Supports: {supported}")
                    st.page_link(module.page_file, label="Open")
