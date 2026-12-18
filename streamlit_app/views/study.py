import ast
import numpy as np
import pandas as pd
import streamlit as st
from research import X, features, table, choices, model, design
from ui import cards, chart, bars, px, go, TEAL, NAVY, label


def diagram(layers):
    fig = go.Figure()
    names = ["Inputs"] + [f"Hidden {j}" for j in range(1, len(layers) - 1)] + ["Output"]
    points = [np.arange(n) - (n - 1) / 2 for n in layers]
    for i, (left, right) in enumerate(zip(points, points[1:])):
        edges = [(a, b) for a in left for b in right]
        fig.add_scatter(
            x=[i, i + 1, None] * len(edges),
            y=[v for a, b in edges for v in (a, b, None)],
            mode="lines",
            line=dict(color="rgba(26,103,127,.13)", width=1),
            hoverinfo="skip",
        )
    for i, ys in enumerate(points):
        text = (
            [label(f) for f in features]
            if i == 0
            else [f"{names[i]} · {j+1}" for j in range(len(ys))]
        )
        fig.add_scatter(
            x=[i] * len(ys),
            y=ys,
            mode="markers",
            marker=dict(size=10 if i else 8, color=TEAL if i else NAVY),
            text=text,
            hovertemplate="%{text}<extra></extra>",
        )
    fig.update_layout(
        showlegend=False,
        xaxis=dict(
            tickvals=list(range(len(layers))),
            ticktext=[f"{n} · {v}" for n, v in zip(names, layers)],
            range=[-0.25, len(layers) - 0.75],
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(visible=False, autorange="reversed"),
    )
    chart(
        fig,
        "Hover over an input to identify its measurement. Lines show dense connections, with no weighting implied",
        420,
    )


def architecture():
    names = {
        "Original ANN · Adam": "Adam",
        "Reconstructed ANN · SCG": "SCG",
        "Regularized ANN": "Regularized",
        "Optimized ANN": "Tuned ANN",
    }
    a, b = st.columns([2, 1])
    name = names[a.selectbox("Network", names.keys())]
    runs = table("runs")
    if name == "Tuned ANN":
        k = b.selectbox("Outer fold", sorted(table("scores").fold.unique()))
        net = model(int(k))
        mlp = net[-1]
        layers = [net.n_features_in_, *mlp.hidden_layer_sizes, mlp.n_outputs_]
        act, solver, alpha, scale = (
            mlp.activation,
            mlp.solver,
            mlp.alpha,
            type(net[0]).__name__,
        )
        rate = mlp.learning_rate_init if solver == "adam" else None
        stop = (
            f"Validation patience of {choices(k)['tuned'].get('patience')} epochs"
            if rate
            else "L-BFGS convergence or iteration limit"
        )
        st.caption(
            "Each outer fold chose a configuration using only five inner folds. Switch folds to see the actual fitted network"
        )
        with st.expander("All selected configurations"):
            st.dataframe(
                pd.DataFrame(
                    [
                        dict(
                            fold=i,
                            settings=str(choices(i)["tuned"]),
                            inner_accuracy=choices(i)["validation"],
                        )
                        for i in range(len(design.folds))
                    ]
                )
            )
            st.caption(
                "Omitted values follow design.ann defaults including one layer of 15 logistic units, standard scaling, L2 of 0.1 and L-BFGS"
            )
    else:
        width = int(runs.loc[runs.model == name, "width"].iloc[0])
        layers = [X.shape[1], width, 2 if name == "SCG" else 1]
        act = "logistic"
        solver, alpha, scale, rate, stop = {
            "Adam": (
                "Adam",
                0.0001,
                "Range [−1, 1]",
                design.LEARNING_RATE,
                f"Validation patience of {design.PATIENCE} epochs",
            ),
            "SCG": (
                "SCG",
                0,
                "Range [−1, 1]",
                None,
                "Six accepted steps without improvement",
            ),
            "Regularized": (
                "L-BFGS",
                0.1,
                "StandardScaler",
                None,
                "Convergence or 500 iterations",
            ),
        }[name]
    params = sum((i + 1) * j for i, j in zip(layers, layers[1:]))
    cards(
        Hidden_layers=len(layers) - 2,
        Hidden_units=" + ".join(map(str, layers[1:-1])),
        Parameters=params,
        Optimizer=solver,
    )
    diagram(layers)
    st.write(
        f"**Hidden activation**  {act}   ·   **Output**  {'two-class softmax' if layers[-1]==2 else 'binary sigmoid'}   ·   **Loss**  cross-entropy   ·   **L2**  {alpha:.5g}"
    )
    st.write(
        f"**Scaling**  {scale}   ·   **Stopping**  {stop}   ·   **Learning rate**  {f'{rate:.5g}' if rate else 'No fixed rate'}"
    )
    with st.expander("How does a network learn?", expanded=True):
        st.write(
            "Forward propagation applies a learned weight to each input and adds a bias to shift the sum. A logistic function squeezes the result between zero and one, tanh between −1 and 1, and ReLU keeps the positive part. Nonlinearity lets the network learn curved boundaries."
        )
        st.write(
            "Cross-entropy penalizes confident errors. Backpropagation calculates how each weight affects that loss. The optimizer uses those derivatives to update the weights. Each receiving neuron also learns one bias."
        )
        st.write(
            "Scaling uses training rows only. Overfitting occurs when training improves while performance on unseen examples deteriorates. Early stopping restores the weights with the lowest validation loss. L2 discourages large weights."
        )
    st.subheader("Recorded learning curve · SCG only")
    h = table("history")
    best = h.validation.idxmin() + 1
    fig = px.line(
        h.assign(Epoch=h.index + 1),
        x="Epoch",
        y=["train", "validation"],
        labels={"value": "Cross-entropy"},
    )
    fig.add_vline(x=best, line_dash="dot", annotation_text=f"Best epoch {best}")
    chart(
        fig,
        "SCG simulation with seed 100. The saved history contains loss and gradient norm. No per-epoch accuracy series was exported",
    )
    if name != "Tuned ANN":
        st.dataframe(
            runs.loc[
                runs.model == name, ["seed", "epoch", "train", "validation", "accuracy"]
            ].rename(columns={"accuracy": "test"}),
            hide_index=True,
            height=200,
        )
        st.caption(
            "Checkpoint accuracy by simulation, expressed as fractions. L-BFGS records iterations"
        )


def taguchi():
    st.write(
        "Does a wider hidden layer improve validation accuracy consistently across splits? Rahman et al. studied width and partition choice. A binary strength-two array needs equal counts of 00, 01, 10 and 11 for every column pair. Since 21 is indivisible by four and the level mapping is unclear, we could not reconstruct the reported L21."
    )
    st.subheader("Full factorial SCG experiment")
    f = table("factorial")
    sweep = table("sweep")
    metric = st.radio(
        "Response",
        ["validation", "snr"],
        horizontal=True,
        format_func=lambda v: (
            "Validation accuracy" if v == "validation" else "Signal-to-noise ratio"
        ),
    )
    fig = px.line(
        f,
        x="width",
        y=metric,
        color="partition",
        markers=True,
        labels={
            "width": "Hidden neurons",
            "validation": "Validation accuracy",
            "snr": "S/N (dB)",
        },
    )
    if metric == "validation":
        fig.update_yaxes(tickformat=".1%")
    chart(
        fig,
        f"Each split gives training, validation and test percentages in that order. The {len(sweep)} fits cover {len(f)} combinations. Test scores were excluded from selection",
    )
    width = st.select_slider(
        "Compare partitions at this width", sorted(f.width.unique()), value=15
    )
    st.dataframe(
        sweep[sweep.width == width]
        .groupby("partition")
        .validation.agg(["mean", "std", "min", "max"])
    )
    st.latex(r"S/N=-10\log_{10}\left(\frac{1}{n}\sum_{i=1}^{n}\frac{1}{a_i^2}\right)")
    st.write(
        "Each a is a validation accuracy in percentage units. The larger-is-better criterion favors consistently high accuracy because low values increase the reciprocal penalty."
    )
    st.subheader("Verified L9 design · four factors at three levels")
    effects = table("effects")
    k = st.selectbox("Outer fold", sorted(effects.fold.unique()))
    search = table("search")
    sub = search[search.fold == k]
    rows = sub[sub.model == "L9"]
    matrix = pd.DataFrame([ast.literal_eval(s) for s in rows.params])
    matrix["Validation"] = rows.validation.to_numpy()
    matrix["S/N (dB)"] = [design.snr(ast.literal_eval(s)) for s in rows.scores]
    st.dataframe(matrix, hide_index=True)
    st.caption(
        "Each pair of factor levels occurs once. Nine runs estimate the main effects but interactions can be confounded"
    )
    factor = st.selectbox("Main effect", effects.factor.unique())
    e = effects[(effects.fold == k) & (effects.factor == factor)]
    chart(
        px.line(
            e,
            x="level",
            y="snr",
            markers=True,
            labels={"level": factor, "snr": "Mean S/N (dB)"},
        ),
        f"Selected level for fold {k} · {e[e.chosen].level.iloc[0]}",
        240,
    )
    ranking = table("ranking").groupby("factor").delta.first()
    bars(
        ranking,
        "Mean S/N range (dB)",
        "A larger average within-fold range indicates greater sensitivity to this factor",
        240,
    )
    confirm = sub[sub.model == "Confirmation"].iloc[0]
    st.write(
        f"**Confirmation**  {confirm.params} yielded {confirm.validation:.2%} on the reused inner folds. This is a descriptive check."
    )
    st.write(
        "Additional optimization compared these runs with controlled ANN variants and Optuna TPE trials. The highest inner mean determined the outer model."
    )
    st.dataframe(
        sub[sub.model.str.startswith(("ANN", "TPE", "Confirmation", "L9"))][
            ["model", "params", "validation", "seconds"]
        ].sort_values("validation", ascending=False),
        hide_index=True,
    )
    st.caption(f"Fold {k} winner · {choices(k)['tuned']}")
