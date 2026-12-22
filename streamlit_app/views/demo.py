import numpy as np
import pandas as pd
import streamlit as st
from research import (
    X,
    features,
    classes,
    examples,
    table,
    parse,
    predict,
    contributions,
    model,
)
from ui import bars, label, chart, go, COLORS, DISCLAIMER


def local(row, k=None):
    effects = contributions(row, k)
    top = effects.abs().nlargest(8).index
    bars(
        effects.loc[top],
        "Change in malignant score",
        "Each bar compares the original score with the score after replacing one feature by its development median. Positive values raise the original score, negative values lower it. Correlated inputs can mask each other. Effects do not add up to the score or establish causality",
        360,
        True,
    )


def output(row, pred, score, k=None):
    name = (
        "Deployment ANN · refitted on all WDBC rows"
        if k is None
        else f"Optimized ANN · held-out fold {k}"
    )
    st.caption(name)
    st.subheader(f"Predicted class · {classes[int(pred)]}")
    fig = go.Figure()
    for cls, val in zip(classes, [1 - score, score]):
        fig.add_bar(
            x=[val],
            y=[""],
            orientation="h",
            marker_color=COLORS[cls],
            name=cls,
            text=[f"{val:.2%}"],
            textposition="inside",
        )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False),
    )
    chart(
        fig,
        f"Malignant score {score:.6g} · uncalibrated network output. This is not a medical risk estimate",
        124,
    )
    local(row, k)


def demo():
    d = examples()
    st.caption(
        "Retrospective demonstration · optimized ANN · each saved decision comes from a model trained without this row"
    )
    state = st.session_state
    if "sample" not in state:
        state.shown = False
        state.revealed = False

    def clear():
        state.shown = False
        state.revealed = False

    def choose(ids):
        state.sample = int(np.random.default_rng().choice(ids))
        clear()

    filters = {
        "Random": d.index,
        "Benign": d[d.target == 0].index,
        "Malignant": d[d.target == 1].index,
        "Correct": d[d.target == d.prediction].index,
        "Misclassified": d[d.target != d.prediction].index,
    }
    for col, (name, ids) in zip(st.columns(5), filters.items()):
        col.button(name, on_click=choose, args=(ids,), width="stretch")
    i = st.number_input("WDBC row index", 0, len(d) - 1, key="sample", on_change=clear)
    r = d.loc[i]
    with st.expander("Review measurements"):
        st.dataframe(X.iloc[[i]].T)
    if st.button("Predict", type="primary"):
        state.shown = True
        state.revealed = False
    if state.get("shown"):
        output(X.iloc[i], r.prediction, r.score, int(r.fold))
        if st.button("Reveal Actual Diagnosis"):
            state.revealed = True
        if state.get("revealed"):
            status = "Correct" if r.prediction == r.target else "Misclassified"
            st.subheader(f"Recorded diagnosis · {classes[int(r.target)]} · {status}")


def manual():
    desc = [
        "Average distance to the contour",
        "Variation in gray levels",
        "Contour length",
        "Enclosed area",
        "Local variation in radius",
        "Perimeter squared divided by area minus one",
        "Severity of concave portions",
        "Number of concave portions",
        "Symmetry of the contour",
        "Coastline approximation minus one",
    ]

    def fill(row):
        for f in features:
            st.session_state["input_" + f] = float(row[f])

    a, b = st.columns(2)
    a.button("Reset to medians", on_click=fill, args=(X.median(),))
    b.button("Load example · WDBC row 0", on_click=fill, args=(X.iloc[0],))
    vals = []
    for j, tab in enumerate(st.tabs(["Mean", "Standard error", "Worst"])):
        with tab:
            st.caption(
                [
                    "Mean across nuclei",
                    "Standard error of each measurement",
                    "Average of the three largest values",
                ][j]
            )
            cols = st.columns(2)
            for n, f in enumerate(features[j * 10 : j * 10 + 10]):
                key = "input_" + f
                st.session_state.setdefault(key, float(X[f].median()))
                with cols[n % 2]:
                    vals.append(
                        st.number_input(
                            label(f), key=key, format="%.9f", step=0.00001, help=desc[n]
                        )
                    )
                    st.caption(f"Observed {X[f].min():g} to {X[f].max():g}")
    return pd.DataFrame([vals], columns=features)


def prediction():
    st.info("This interactive demonstration uses the optimized ANN, not the 98.77% Smoothed Stacking research ensemble.")
    mode = st.radio(
        "Input",
        ["Demo sample", "Manual input", "CSV upload"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.caption(DISCLAIMER)
    if mode == "Demo sample":
        demo()
        return
    pipe = model()
    st.write(
        f"Deployment ANN · {type(pipe[0]).__name__} and {pipe[-1].hidden_layer_sizes[0]} {pipe[-1].activation} hidden units. This separate full-data fit has no independent test result. Use educational examples only."
    )
    try:
        if mode == "CSV upload":
            st.download_button(
                "Download CSV template",
                X.iloc[:1].to_csv(index=False),
                "wdbc_template.csv",
                "text/csv",
            )
            st.caption(
                "Replace the example row with measurements in the same order. Omit identifiers and diagnoses"
            )
            file = st.file_uploader("UTF-8 CSV", type=["csv"])
            if file is None:
                return
            frame = parse(file.getvalue())
            st.dataframe(frame, height=160)
        else:
            frame = manual()
        outside = (frame < X.min()) | (frame > X.max())
        if outside.any().any():
            st.warning(
                "Outside observed training ranges · "
                + ", ".join(frame.columns[outside.any()])
                + ". Values will be used unchanged."
            )
        i = (
            st.number_input("Row to explain", 1, len(frame)) - 1
            if len(frame) > 1
            else 0
        )
        if st.button("Predict", type="primary"):
            result = predict(frame)
            if mode == "CSV upload":
                st.dataframe(result, hide_index=True)
                st.download_button(
                    "Download predictions",
                    result.to_csv(index=False),
                    "predictions.csv",
                    "text/csv",
                    on_click="ignore",
                )
            output(frame.iloc[i], classes.index(result.iloc[i, 1]), result.iloc[i, 2])
    except (ValueError, FloatingPointError, OverflowError) as e:
        st.error(f"Check your measurements. {e}")


def explain():
    st.subheader("Global permutation importance")
    imp = table("importance_mean").dropna(subset=["drop"])
    names = ["Tuned ANN", "Stack"] + sorted(set(imp.model) - {"Tuned ANN"})
    name = st.selectbox("Evaluated procedure", names)
    s = (
        table("stack_importance").groupby("feature")["drop"].mean()
        if name == "Stack"
        else imp[imp.model == name].set_index("feature")["drop"]
    )
    n = st.slider("Features shown", 5, 30, 10)
    bars(
        100 * s.nlargest(n),
        "Mean accuracy drop (percentage points)",
        "A larger drop after shuffling indicates greater reliance on that feature across held-out folds. Redundant measurements can share importance. Small negative estimates are possible",
        100 + n * 28,
    )
    st.subheader("Individual explanation · optimized ANN only")
    d = examples()
    i = st.number_input("Retrospective WDBC row", 0, len(d) - 1)
    r = d.loc[i]
    output(X.iloc[i], r.prediction, r.score, int(r.fold))
