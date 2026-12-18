import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from research import APP

TEAL, NAVY, GREEN, RED = "#106f80", "#102a43", "#16765f", "#b03d51"
COLORS = {"Benign": GREEN, "Malignant": RED}
px.defaults.color_discrete_sequence = [
    TEAL,
    "#627394",
    "#ad6331",
    "#705287",
    "#438262",
    "#b03d51",
    "#526570",
]
DISCLAIMER = "This application is developed for academic research and educational purposes only. It is not a clinically validated diagnostic system."
TITLE = "Breast Cancer Classification Using Artificial Neural Networks and Taguchi Optimization"


def label(name):
    return name.replace("se_", "standard_error_").replace("_", " ").title()


def cards(**values):
    markup = "".join(
        f'<div><span>{name.replace("_"," ")}</span><strong>{value}</strong></div>'
        for name, value in values.items()
    )
    st.html(f'<div class="numbers">{markup}</div>')


def chart(fig, note, height=320):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=24, t=16, b=16),
        font=dict(family="Segoe UI, Arial", size=14, color=NAVY),
        legend=dict(orientation="h", y=-0.22, title_text=""),
        colorway=px.defaults.color_discrete_sequence,
        transition_duration=0,
    )
    fig.update_xaxes(gridcolor="#edf1f5", automargin=True)
    fig.update_yaxes(gridcolor="#edf1f5", automargin=True)
    st.plotly_chart(
        fig,
        theme=None,
        config={"displaylogo": False, "displayModeBar": False, "scrollZoom": False},
    )
    st.caption(note)


def bars(series, axis, note, height=320, signed=False):
    s = series.sort_values()
    colors = [TEAL if (v >= 0 if signed else v == s.max()) else "#7890a7" for v in s]
    fig = go.Figure(
        go.Bar(
            x=s.values,
            y=[label(x) for x in s.index],
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_xaxes(title=axis)
    chart(fig, note, height)


def go_to(page):
    st.session_state.page = page


def link(title, page, primary=False):
    st.button(
        title,
        on_click=go_to,
        args=(page,),
        type="primary" if primary else "secondary",
        width="stretch",
    )
