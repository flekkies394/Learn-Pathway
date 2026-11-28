"""Learn-Pathway dashboard entry point.

Run from the project root:
    streamlit run app/Home.py
Then open http://localhost:8501
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent / "src"))

st.set_page_config(page_title="Learn-Pathway", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")

import ui  # noqa: E402

ui.inject_css()

pages = {
    "Start": [
        st.Page("views/overview.py", title="Overview", icon=":material/explore:", default=True),
    ],
    "Tutor workspace": [
        st.Page("views/support_list.py", title="Learners to support", icon=":material/support_agent:"),
        st.Page("views/learner_profile.py", title="Learner profile", icon=":material/person_search:"),
    ],
    "Research findings": [
        st.Page("views/pathways.py", title="Learning pathways (RQ1)", icon=":material/route:"),
        st.Page("views/states.py", title="Engagement states (RQ2)", icon=":material/timeline:"),
        st.Page("views/early_detection.py", title="Early detection (RQ3)", icon=":material/speed:"),
        st.Page("views/fairness.py", title="Fairness audit", icon=":material/balance:"),
    ],
    "Evaluation": [
        st.Page("views/evaluation.py", title="Usability and usefulness (RQ4)", icon=":material/rate_review:"),
    ],
    "About the study": [
        st.Page("views/data_method.py", title="Data and method", icon=":material/dataset:"),
        st.Page("views/ethics.py", title="Ethics and limitations", icon=":material/policy:"),
    ],
}

with st.sidebar:
    st.markdown("### Learn-Pathway")
    st.caption("Early detection of ineffective learning pathways")

nav = st.navigation(pages)
ui.sidebar_status(ui.store())
nav.run()
