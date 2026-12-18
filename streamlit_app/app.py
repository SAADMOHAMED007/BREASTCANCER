import sys

sys.dont_write_bytecode = True
import streamlit as st

st.set_page_config(
    page_title="NeuroBreast AI", layout="wide", initial_sidebar_state="auto"
)
from ui import APP, DISCLAIMER, go_to
from views import overview, study, evaluation, demo

pages = {
    "Home": ("home", overview.home),
    "Dataset Exploration": ("table_chart", overview.dataset),
    "ANN Architecture": ("account_tree", study.architecture),
    "Taguchi Optimization": ("tune", study.taguchi),
    "Model Performance": ("bar_chart", evaluation.performance),
    "Prediction Center": ("biotech", demo.prediction),
    "Explainable AI": ("manage_search", demo.explain),
    "Research Comparison": ("compare_arrows", evaluation.comparison),
    "About the Project": ("info", overview.about),
}
st.html(APP / "style.css")
page = st.session_state.setdefault("page", "Home")
with st.sidebar:
    st.html('<div class="brand">NeuroBreast <span>AI</span></div>')
    for i, (name, (icon, _)) in enumerate(pages.items()):
        if i in (5, 7):
            st.divider()
        st.button(
            name,
            key="nav_" + icon,
            icon=f":material/{icon}:",
            width="stretch",
            type="primary" if name == page else "secondary",
            on_click=go_to,
            args=(name,),
        )
    st.divider()
    st.caption("Esprit")
    st.caption("Business Analytics · Machine Learning Academic Project")
if page != "Home":
    st.title(page)
pages[page][1]()
st.divider()
st.caption(DISCLAIMER)
