import json
import numpy as np
import pandas as pd
import streamlit as st
from research import APP, ROOT, X, y, features, classes, table, examples
from ui import TITLE, COLORS, cards, link, label, px, chart


def home():
    scores = table("scores")
    folds = scores.fold.nunique()
    acc = scores.groupby("model").accuracy.mean()
    final = table("followup_highlights").set_index("stage").loc["Smoothed stack"]
    p = pd.read_csv(ROOT / "results/stability/predictions.csv").query("model == 'Smoothed stack (unweighted)'").set_index("row").sort_index()
    st.title("NeuroBreast AI")
    st.subheader(TITLE)
    st.caption(
        "Esprit · Business Analytics · Machine Learning Academic Project"
    )
    cards(
        Observations=len(X),
        Predictive_features=len(features),
        Optimized_ANN=f"{acc['Tuned ANN']:.2%}",
        **{"Best CV · Smoothed Stacking": f"{final.accuracy:.2%}"},
    )
    st.caption(
        f"Mean test accuracy across {folds} matched outer folds · {len(acc)} original procedures · {len(table('followup_comparison'))} exploratory follow-up procedures"
    )
    a, b = st.columns([1.8, 1], gap="medium")
    with a:
        content = ""
        for k, g in p.groupby("fold"):
            marks = ""
            for row, r in g.iterrows():
                state = (
                    "correct"
                    if r.target == r.prediction
                    else ("miss" if r.target else "flag")
                )
                marks += f'<i class="{state}" title="Row {row} · {state}"></i>'
            content += f'<div class="fold">Fold {k}<div>{marks}</div><b>{(g.prediction==g.target).sum()} / {len(g)}</b></div>'
        st.html(
            f'<div class="sheet"><h3>Smoothed Stacking · held-out predictions</h3>{content}</div>'
        )
        st.caption(
            f"One mark per observation in row order within each fold. Teal shows {(p.target==p.prediction).sum()} correct decisions, red shows {(p.target>p.prediction).sum()} missed malignant cases and amber shows {(p.target<p.prediction).sum()} false alarms"
        )
    with b:
        st.subheader("How did the ensemble improve?")
        st.write(
            "The original stacking ensemble reached 98.24%. By averaging the three best inner-validation configurations per model family, the new smoothed ensemble reached 98.77% on the same folds: 562 correct decisions and 7 errors. The result is exploratory."
        )
        link("Make a Prediction", "Prediction Center", True)
        link("View Research Results", "Research Comparison")
    st.subheader("Research workflow")
    st.html(
        '<div class="flow">'
        + "<span>→</span>".join(
            [
                "Dataset",
                "Preprocessing",
                "ANN and ML training",
                "Inner tuning and smoothing",
                "Validation",
                "Prediction",
            ]
        )
        + "</div>"
    )
    st.write(
        f"Rahman et al. proposed using Taguchi design to select the hidden width. We replayed Adam, reconstructed scaled conjugate gradient training and tested a balanced L9 design alongside additional tuning. The original stack reached {acc.max():.2%}. The follow-up smoothed stack achieved {final.accuracy:.2%} on the same ten folds, which numerically exceeds the paper's 98.70% ten-fold benchmark. The follow-up is exploratory; the separate 98.80% repeated-test benchmark was not exceeded."
    )
    a, b = st.columns(2)
    with a:
        link("Explore Dataset", "Dataset Exploration")
    with b:
        link("Explore ANN Architecture", "ANN Architecture")


def dataset():
    df = X.assign(Diagnosis=np.array(classes)[y])
    cards(
        Observations=len(X),
        Features=X.shape[1],
        Missing=X.isna().sum().sum(),
        Duplicates=X.duplicated().sum(),
    )
    a, b = st.columns([1, 2])
    with a:
        counts = df.Diagnosis.value_counts().reset_index()
        chart(
            px.pie(
                counts,
                names="Diagnosis",
                values="count",
                color="Diagnosis",
                color_discrete_map=COLORS,
                hole=0.68,
            ).update_traces(textinfo="value"),
            "Benign (0) is the more frequent label. Malignant (1) is the positive class",
        )
    with b:
        x = st.selectbox("Measurement", features, format_func=label)
        chart(
            px.histogram(
                df,
                x=x,
                color="Diagnosis",
                color_discrete_map=COLORS,
                barmode="overlay",
                opacity=0.72,
                labels={x: label(x)},
            ),
            "Overlapping bins show where both diagnoses share similar measurements",
            240,
        )
    tabs = st.tabs(["Class comparison", "Scatterplot", "Correlations", "Statistics"])
    with tabs[0]:
        chart(
            px.box(
                df,
                x=x,
                y="Diagnosis",
                color="Diagnosis",
                color_discrete_map=COLORS,
                labels={x: label(x)},
            ),
            "The line marks the median and the box spans the middle half of each class",
        )
        st.dataframe(df.groupby("Diagnosis")[x].describe())
    with tabs[1]:
        z = st.selectbox(
            "Vertical axis", [f for f in features if f != x], format_func=label
        )
        chart(
            px.scatter(
                df,
                x=x,
                y=z,
                color="Diagnosis",
                symbol="Diagnosis",
                opacity=0.7,
                color_discrete_map=COLORS,
                labels={x: label(x), z: label(z)},
                render_mode="svg",
            ),
            "Each point represents a WDBC observation. Compare class overlap across feature pairs",
        )
    with tabs[2]:
        subset = st.multiselect(
            "Features to compare · leave empty for all", features, format_func=label
        )
        chart(
            px.imshow(
                X[subset or features].corr(),
                zmin=-1,
                zmax=1,
                color_continuous_scale=["#a74b5e", "white", "#106f80"],
                aspect="auto",
            ),
            "Pearson correlation ranges from −1 to +1. Strong associations can indicate redundant inputs",
            640,
        )
    with tabs[3]:
        st.dataframe(X.describe().T)
    st.subheader("WDBC records")
    selected = st.multiselect("Diagnosis", classes, default=classes)
    st.dataframe(df.loc[df.Diagnosis.isin(selected), ["Diagnosis", *features]])
    st.caption(
        "Click any header to sort. Indices are zero-based file positions. Patient IDs are excluded"
    )


def about():
    st.subheader("Esprit")
    st.write("Business Analytics · Machine Learning Academic Project")
    st.write(TITLE)
    st.write(
        "Our five-person team examined the reproducibility of hidden-layer tuning and compared errors, uncertainty and compute time on matched folds."
    )
    st.markdown(
        "[Rahman et al. · PeerJ Computer Science](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)  ·  [UCI Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)"
    )
    pdf = ROOT / "report/study.pdf"
    if pdf.exists():
        st.download_button(
            "Download scientific report", pdf.read_bytes(), pdf.name, "application/pdf"
        )
    st.info("The 98.77% smoothed ensemble is evaluated on held-out folds; the Prediction Center remains a separate educational ANN demonstration, not that ensemble.")
    st.subheader("Limitations and next steps")
    st.write(
        "One small, previously explored dataset limits generalization. Fold estimates share training rows. Future work should pre-register the comparison, evaluate calibration and validate on an independent cohort."
    )
    st.caption(
        "Python · Streamlit · pandas · NumPy · SciPy · scikit-learn · Plotly · joblib · permutation importance"
    )
    team = json.loads((APP / "team.json").read_text())
    st.subheader("Project credits")
    st.caption("Configure names and roles in team.json or edit here for this session")
    info = st.session_state.get("credits", team)
    with st.form("team"):
        prof = st.text_input("Professor", info["professor"])
        year = st.text_input("Academic year", info["year"])
        students = []
        for i, s in enumerate(info["students"], 1):
            a, b = st.columns([1, 2])
            students.append(
                dict(
                    name=a.text_input(f"Student {i}", s["name"]),
                    contribution=b.text_input(f"Contribution {i}", s["contribution"]),
                )
            )
        if st.form_submit_button("Apply credits"):
            st.session_state.credits = dict(
                professor=prof, year=year, students=students
            )
    st.download_button(
        "Download team.json",
        json.dumps(st.session_state.get("credits", team), indent=2),
        "team.json",
        "application/json",
    )
