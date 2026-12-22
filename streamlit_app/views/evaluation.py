import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve, precision_recall_curve
from research import ROOT, classes, table, design
from ui import cards, chart, px, go, TEAL

RATES = ["accuracy", "balanced", "precision", "sensitivity", "specificity", "f1", "auc"]


def group(m):
    if "ANN" in m or m == "MLP":
        return "ANN"
    if m.startswith("FS "):
        return "Feature selection"
    if m in [
        "Stack",
        "Hard vote",
        "Soft vote",
        "Weighted",
        "Random forest",
        "Extra trees",
        "Gradient boosting",
        "LightGBM",
        "CatBoost",
        "XGBoost",
        "Tuned GB",
        "Tuned Extra",
        "Bagged trees",
        "RUSBoost",
        "AdaBoost",
        "Subspace KNN",
        "Subspace LDA",
    ]:
        return "Ensemble"
    return "Classical ML"


def followup_performance():
    """Show genuine post-study results independently of frozen protocol B."""
    h = table("followup_highlights")
    final = h.set_index("stage").loc["Smoothed stack"]
    st.subheader("Final exploratory improvement")
    cards(
        Mean_CV_accuracy=f"{final.accuracy:.2%}",
        Gain=f"+{final.gain_pp:.2f} pp",
        Correct=f"{int(final.correct)}/569",
        Errors=int(final.errors),
    )
    st.caption("Same ten outer folds and all 569 records as the original stack. Inner-only fitting; the follow-up is exploratory.")
    variant = st.selectbox("Follow-up ensemble", ["Smoothed stack (unweighted)", "Smoothed vote"], key="followup_model")
    row = h.set_index("stage").loc["Smoothed stack" if variant.startswith("Smoothed stack") else "Smoothed vote"]
    left, right = st.columns(2)
    with left:
        fig = px.imshow([[row.tn,row.fp],[row.fn,row.tp]],x=classes,y=classes,text_auto=True,color_continuous_scale=["#eef5f8",TEAL],labels={"x":"Predicted","y":"Actual"},aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, f"{int(row.correct)} correct, {int(row.fn)} missed malignant cases, {int(row.fp)} false positives", 300)
    with right:
        folds = pd.read_csv(ROOT/"results/stability/scores.csv").query("model == @variant")
        chart(px.bar(folds,x="fold",y="accuracy",labels={"fold":"Outer fold","accuracy":"Accuracy"}).update_yaxes(range=[0,1.02],tickformat=".0%"),"Each held-out fold is evaluated once",300)
    st.dataframe(h[["stage","accuracy","correct","errors","fp","fn","sensitivity","specificity"]].style.format({"accuracy":"{:.2%}","sensitivity":"{:.2%}","specificity":"{:.2%}"}), hide_index=True)
    all_results = table("followup_comparison")
    with st.expander("All exploratory follow-up procedures"):
        st.dataframe(all_results[["experiment","model","accuracy","correct","errors","fp","fn","gain_pp"]],hide_index=True)
        st.download_button("Download follow-up results CSV",all_results.to_csv(index=False),"followup_comparison.csv","text/csv")
    st.divider()
    st.subheader("Original frozen model evaluation")


def performance():
    followup_performance()
    comp = table("comparison")
    outer = comp[comp.protocol == "B folds"].copy()
    outer["Family"] = outer.model.map(group)
    a, b = st.columns(2)
    family = a.selectbox(
        "Model family", ["ANN", "Classical ML", "Ensemble", "Feature selection", "All"]
    )
    view = outer if family == "All" else outer[outer.Family == family]
    order = view.sort_values("accuracy", ascending=False).model.tolist()
    m = b.selectbox(
        "Procedure",
        order,
        index=order.index("Tuned ANN") if "Tuned ANN" in order else 0,
    )
    r = outer.set_index("model").loc[m]
    p = table("predictions")
    p = p[p.model == m]
    st.caption(
        "Protocol B · ten matched outer test folds · tuning uses five inner folds where applicable"
    )
    cards(
        Accuracy=f"{r.accuracy:.2%}",
        Balanced_accuracy=f"{r.balanced:.2%}",
        Precision=f"{r.precision:.2%}",
        Sensitivity=f"{r.sensitivity:.2%}",
    )
    cards(
        Specificity=f"{r.specificity:.2%}",
        F1_score=f"{r.f1:.2%}",
        ROC_AUC=f"{r.auc:.4f}",
        Accuracy_SD=f"{r.sd*100:.2f} pp",
    )
    st.caption(
        f"Unweighted fold means · sensitivity equals malignant recall · {r.seconds:.2f} seconds total including applicable search time"
    )
    tabs = st.tabs(
        [
            "Errors",
            "ROC and precision–recall",
            "Fold distribution",
            "Cost and comparison",
        ]
    )
    with tabs[0]:
        a, b = st.columns([1.2, 1])
        with a:
            fig = px.imshow(
                [[r.tn, r.fp], [r.fn, r.tp]],
                x=classes,
                y=classes,
                text_auto=True,
                color_continuous_scale=["#eef5f8", TEAL],
                labels={"x": "Predicted", "y": "Actual"},
                aspect="auto",
            )
            fig.update_layout(coloraxis_showscale=False)
            chart(
                fig,
                f"{int(r.tp+r.tn)} of {len(p)} correct · {int(r.fn)} false negatives · {int(r.fp)} false positives",
            )
        with b:
            pooled = design.metrics(
                p.target.to_numpy(), p.score.to_numpy(), p.prediction.to_numpy()
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Fold mean": r[RATES].astype(float),
                        "Pooled": [pooled[k] for k in RATES],
                    },
                    index=RATES,
                ).round(5)
            )
            st.caption(
                "Pooled metrics use all held-out rows together. Precision is set to zero when no positives are predicted"
            )
    with tabs[1]:
        fpr, tpr, _ = roc_curve(p.target, p.score)
        precision, recall, _ = precision_recall_curve(p.target, p.score)
        for x, y, xname, yname in [
            (fpr, tpr, "False positive rate", "True positive rate"),
            (recall, precision, "Recall", "Precision"),
        ]:
            fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line_color=TEAL))
            fig.update_xaxes(title=xname, range=[0, 1])
            fig.update_yaxes(title=yname, range=[0, 1.02])
            chart(
                fig,
                "Pooled ranking across thresholds. Fold-specific score scales can differ, especially for decision margins",
            )
    with tabs[2]:
        scores = table("scores")
        chart(
            px.strip(
                scores[scores.model == m],
                x="accuracy",
                hover_data=["fold"],
                labels={"accuracy": "Outer test accuracy"},
            ).update_xaxes(tickformat=".1%"),
            "Each point represents one held-out fold",
            200,
        )
        runs = table("runs")
        st.subheader("Separate protocol A · repeated splits")
        chart(
            px.box(
                runs,
                x="model",
                y="accuracy",
                points="all",
                hover_data=["seed"],
                labels={"accuracy": "Test accuracy", "model": "Procedure"},
            ).update_yaxes(tickformat=".0%"),
            "Thirty simulations per procedure. Test rows recur across splits. SCG 399 uses a separate partition interpretation",
        )
    with tabs[3]:
        chart(
            px.scatter(
                view,
                x="seconds",
                y="accuracy",
                hover_name="model",
                log_x=True,
                labels={
                    "seconds": "Total seconds · log scale",
                    "accuracy": "Mean accuracy",
                },
            ).update_yaxes(tickformat=".1%"),
            "Training and search times depend on machine load. Shared work prevents summing times across procedures",
        )
        subset = view.sort_values("accuracy").tail(12)
        chart(
            px.bar(
                subset,
                x="accuracy",
                y="model",
                orientation="h",
                labels={"accuracy": "Mean test accuracy", "model": ""},
            ).update_xaxes(range=[0, 1], tickformat=".0%"),
            "Up to twelve leading procedures in the selected family",
            400,
        )
        chart(
            px.bar(
                subset,
                y="model",
                x=["fn", "fp"],
                orientation="h",
                barmode="group",
                labels={"value": "Count", "model": ""},
            ),
            "fn counts missed malignant cases and fp counts false alarms",
            440,
        )
    st.subheader("All outer procedures")
    sort = st.selectbox("Sort by", ["accuracy", "sensitivity", "f1", "auc", "seconds"])
    data = outer.drop(columns="article_accuracy").sort_values(
        sort, ascending=sort == "seconds"
    )
    st.dataframe(data, hide_index=True)
    st.download_button(
        "Download comparison CSV",
        data.to_csv(index=False),
        "procedures.csv",
        "text/csv",
    )


def comparison():
    d = table("comparison")
    paper = table("published_3").iloc[-1]
    cv = table("published_7").iloc[-1]
    rep = d[d.protocol == "A repeats"].set_index("model")
    folds = d[d.protocol != "A repeats"].set_index("model")
    st.write(
        f"Rahman et al. reported {paper.train:.2f}% mean training and {paper.validation:.2f}% validation accuracy. The comparisons below use test results only."
    )

    def compare(title, ref, source, names, note):
        st.subheader(title)
        labels = ["Published ANN"] + list(names.values())
        values = [ref] + [source.loc[n, "accuracy"] * 100 for n in names]
        fig = go.Figure(
            go.Bar(
                y=labels,
                x=values,
                orientation="h",
                text=[f"{v:.2f}%" for v in values],
                textposition="inside",
                marker_color=["#55667a"]
                + [
                    TEAL if n in ["Tuned ANN", "Regularized"] else "#6c8299"
                    for n in names
                ],
            )
        )
        fig.update_xaxes(range=[0, 100], title="Mean test accuracy (%)")
        fig.update_yaxes(autorange="reversed")
        chart(fig, note, 80 + 44 * len(labels))

    base = {"Adam": "Original Adam", "SCG": "Reconstructed SCG"}
    compare(
        "A · Thirty simulations",
        paper.test,
        rep,
        {**base, "Regularized": "Regularized ANN"},
        "Student runs use 70/15/15 splits. Adam and regularized runs are stratified. SCG uses random allocation. Published partitions are ambiguous",
    )
    compare(
        "B · Ten-fold cross-validation",
        cv.test,
        folds,
        {
            **base,
            "Tuned ANN": "Optimized ANN",
            "Quadratic SVM": "Quadratic SVM",
            "Stack": "Stacking ensemble",
        },
        "Student procedures share outer folds. Adam and SCG reserve stopping data. Tuning uses inner validation and stacking uses inner predictions. Published folds are unknown",
    )
    h = table("followup_highlights")
    final = h.set_index("stage").loc["Smoothed stack"]
    st.subheader("C · Post-study improvement on the same outer folds")
    compare_data = pd.DataFrame({"Procedure":["Original stack","Expanded stack","Article Table 7","Smoothed stack"],"Accuracy":[h.iloc[0].accuracy,h.iloc[1].accuracy,cv.test/100,final.accuracy]})
    chart(px.bar(compare_data,x="Accuracy",y="Procedure",orientation="h",text=compare_data.Accuracy.map(lambda x:f"{x:.2%}")).update_xaxes(range=[0,1],tickformat=".0%"),"The article's folds are unknown. The local procedures use identical outer folds.",300)
    cards(Final_CV=f"{final.accuracy:.2%}", Gain_vs_original=f"+{final.gain_pp:.2f} pp", Correct=f"{int(final.correct)}/569")
    st.write("The top three candidates in each preprocessing/model family are averaged after normalizing their decision margins. Logistic regression learns to combine the resulting 29 family scores. This reduced errors from ten to seven. The result exceeds the 98.70% benchmark numerically; it is not independent confirmation of superiority.")
    stats = table("followup_statistics").set_index("comparison").loc["Original stack"]
    st.subheader("Paired statistical diagnostics")
    st.write(f"Corrected cases: {int(stats.corrected)}; new errors: {int(stats.regressed)}. Exact McNemar p={stats.mcnemar_p:.3f}; approximate corrected paired t-test p={stats.corrected_t_p:.3f}. The 95% interval ({stats.ci_low_pp:+.3f} to {stats.ci_high_pp:+.3f} percentage points) includes zero.")
    st.info("Exploratory out-of-fold diagnostics do not establish statistical superiority. Training sets overlap, the winner was selected after multiple experiments, and the article's matched predictions are unavailable.")
    a, t, s, f = [folds.loc[m] for m in ["Adam", "Tuned ANN", "Stack", "ANN reference"]]
    pair = table("paired").set_index("model").loc["Tuned ANN"]
    st.write(
        f"Adam reached {a.accuracy:.2%} and the optimized ANN reached {t.accuracy:.2%}, a gain of {100*pair.delta:.2f} percentage points. The approximate paired interval ({100*pair.low:.2f} to {100*pair.high:.2f} points) includes zero. The original stack reached {s.accuracy:.2%}; the subsequent smoothed stack reaches {final.accuracy:.2%}. The separate thirty-run 98.80% mean remains unreproduced."
    )
    st.write(
        f"The fixed regularized ANN took {f.seconds:.2f} s for {int(f.fn+f.fp)} errors. The optimized ANN took {t.seconds:.2f} s including search for {int(t.fn+t.fp)} errors. Unequal fold sizes explain the small difference in means."
    )
    st.subheader("Why do our results differ from the published article?")
    st.write(
        "Possible sources include MATLAB versus Python optimizers and initialization, unavailable random seeds, different partition interpretations, unclear L21 coding and different validation rules. A small dataset and overlapping training sets introduce uncertainty. We cannot isolate a single cause."
    )
    st.subheader("Our Scientific Contributions")
    st.write(
        f"Our independent reproduction audited the published design and substituted a verified L9 array. We fitted preprocessing inside training splits, used nested validation for advanced tuning and evaluated {len(d[d.protocol=='B folds'])} procedures. We also analyzed computation time, explained held-out predictions, tested smoothed stacking in the follow-up and retained a separate interactive ANN demonstration."
    )
    with st.expander("Inspect the article tables"):
        st.dataframe(table("published_3"), hide_index=True)
        st.dataframe(table("published_7"), hide_index=True)
