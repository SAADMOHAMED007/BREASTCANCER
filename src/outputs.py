from design import *
from scipy.stats import t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#243752",
        "axes.titlecolor": "#163553",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.prop_cycle": plt.cycler(
            color=["#176884", "#D66334", "#389674", "#855CB7", "#AA375E"]
        ),
    }
)


def read(name):
    return pd.read_csv(T / (name + ".csv"))


def save(name):
    fig = plt.gcf()
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(F / (name + "." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def eda():
    d = df[features]
    desc = d.describe().T
    q1, q3 = d.quantile(0.25), d.quantile(0.75)
    desc["outside_IQR"] = (
        (d < q1 - 1.5 * (q3 - q1)) | (d > q3 + 1.5 * (q3 - q1))
    ).sum()
    desc["VIF"] = np.linalg.inv(d.corr()).diagonal()
    desc["dtype"] = d.dtypes.astype(str)
    desc.to_csv(T / "description.csv")
    df.groupby("diagnosis")[features].describe().T.to_csv(T / "classes.csv")
    d.corr().to_csv(T / "correlations.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for i, name in enumerate(["Benign", "Malignant"]):
        sub = d[y == i]
        ax[0].bar_label(ax[0].bar(name, len(sub)))
        ax[1].scatter(
            sub.worst_radius, sub.worst_concave_points, s=10, alpha=0.6, label=name
        )
    ax[0].set(ylabel="Records", ylim=(0, 405), title="Diagnostic labels")
    ax[1].set(
        xlabel="Worst radius", ylabel="Worst concave points", title="Size and contour"
    )
    ax[1].legend()
    save("overview")
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(d.corr(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(30), features, rotation=90, fontsize=8)
    ax.set_yticks(range(30), features, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson correlation")
    save("correlation")
    fig, axes = plt.subplots(6, 5, figsize=(14, 13))
    for a, f in zip(axes.flat, features):
        a.hist(
            [d[f][y == i] for i in [0, 1]],
            bins=18,
            density=True,
            histtype="step",
            linewidth=1.6,
            label=["Benign", "Malignant"],
        )
        a.set_title(f, fontsize=10)
        a.set_yticks([])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Within-class densities   /   blue benign    •    orange malignant")
    save("distributions")


def article():
    q = read("sweep")
    grid = (
        q.groupby(["partition", "width"])
        .agg(
            train=("train", "mean"),
            validation=("validation", "mean"),
            snr=("validation", snr),
        )
        .reset_index()
    )
    grid.to_csv(T / "factorial.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for a, v in zip(axes, ["validation", "snr"]):
        for p, g in grid.groupby("partition"):
            a.plot(g.width, g[v], ".-", label=p)
        a.set(
            xlabel="Hidden units",
            ylabel="Validation accuracy"
            if v == "validation"
            else "Larger-is-better S/N (dB)",
        )
    axes[0].legend(fontsize=8)
    save("sweep")
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.axis("off")
    for i, txt in enumerate(
        [
            "30 inputs\ntraining scale",
            "15 hidden units\nlogistic sigmoid",
            "2 logits\nsoftmax",
            "Decision\nP(M) > 0.5",
        ]
    ):
        ax.text(
            0.12 + 0.25 * i,
            0.5,
            txt,
            ha="center",
            va="center",
            color="white",
            bbox=dict(
                boxstyle="round,pad=.9",
                fc=["#176884", "#12495E", "#237D70", "#A54A24"][i],
                ec="none",
            ),
        )
        if i < 3:
            ax.annotate(
                "",
                (0.28 + 0.25 * i, 0.5),
                (0.21 + 0.25 * i, 0.5),
                arrowprops=dict(arrowstyle="->"),
            )
    save("architecture")
    h = read("history")
    ex = read("example")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for c in ["train", "validation"]:
        axes[0].semilogy(h.index + 1, h[c], label=c)
    axes[0].axvline(h.validation.idxmin() + 1, ls=":", color="gray")
    axes[0].legend()
    axes[0].set(xlabel="Accepted update", ylabel="Cross-entropy")
    axes[1].semilogy(h.index + 1, h.gradient)
    axes[1].set(xlabel="Accepted update", ylabel="Gradient norm")
    for name, g in ex.groupby("group"):
        axes[2].hist(
            g.target - g.score, bins=np.linspace(-1, 1, 21), histtype="step", label=name
        )
    axes[2].legend()
    axes[2].set(xlabel="Target minus probability", ylabel="Records")
    save("learning")
    panels(
        ex.assign(prediction=ex.score > 0.5, model=ex.group),
        ["Train", "Validation", "Test"],
        "example",
    )


def panels(d, names, file):
    fig, ax = plt.subplots(1, len(names) + 1, figsize=(3.2 * (len(names) + 1), 3.2))
    for a, name in zip(ax, names):
        g = d[d.model == name]
        cm = confusion_matrix(g.target, g.prediction)
        a.imshow(cm, cmap="Blues")
        for i, j in np.ndindex(2, 2):
            a.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                color="white" if cm[i, j] > 0.5 * cm.max() else "black",
            )
        a.set(
            title=name, xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True"
        )
        ax[-1].plot(*roc_curve(g.target, g.score)[:2], label=name)
    ax[-1].plot([0, 1], [0, 1], "--", color="gray")
    ax[-1].legend(fontsize=8)
    ax[-1].set(xlabel="False positive rate", ylabel="True positive rate")
    save(file)


def interval(z, r):
    half = t.ppf(0.975, len(z) - 1) * z.std() * np.sqrt(1 / len(z) + r)
    return z.mean() - half, z.mean() + half


def summarize():
    runs, cv, b = map(read, ["runs", "cv", "scores"])
    comp = []
    for label, d in [("A repeats", runs), ("A folds", cv), ("B folds", b)]:
        for m, g in d.groupby("model"):
            ratio = (
                g.ntest.mean() / (569 - g.ntest.mean())
                if label == "A repeats"
                else 1 / (len(folds) - 1)
            )
            lo, hi = interval(g.accuracy, ratio)
            ref = (0.988 if label == "A repeats" else 0.987) if m == "SCG" else np.nan
            comp.append(
                dict(
                    model=m,
                    protocol=label,
                    article_accuracy=ref,
                    **g[
                        [
                            "accuracy",
                            "balanced",
                            "precision",
                            "sensitivity",
                            "specificity",
                            "f1",
                            "auc",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                    **g[["tn", "fp", "fn", "tp"]].sum().to_dict(),
                    sd=g.accuracy.std(),
                    low=max(lo, 0),
                    high=min(hi, 1),
                    seconds=g.seconds.sum(),
                    difference_vs_Adam=g.accuracy.mean()
                    - (runs if label == "A repeats" else cv)
                    .query("model=='Adam'")
                    .accuracy.mean()
                    if label != "A repeats"
                    or m in ["Adam", "Regularized", "sgd", "lbfgs"]
                    else np.nan,
                )
            )
    summary = pd.DataFrame(comp)
    summary.to_csv(T / "comparison.csv", index=False)
    paired = []
    for m, g in b.groupby("model"):
        z = (
            g.set_index("fold").accuracy
            - cv.query("model=='Adam'").set_index("seed").accuracy
        )
        lo, hi = interval(z, 1 / (len(folds) - 1))
        paired.append(
            dict(
                model=m,
                delta=z.mean(),
                low=lo,
                high=hi,
                wins=(z > 0).sum(),
                ties=(z == 0).sum(),
            )
        )
    pd.DataFrame(paired).to_csv(T / "paired.csv", index=False)
    pred = read("predictions")
    errors = pred.query("target!=prediction").copy()
    errors["type"] = np.where(errors.target == 1, "FN", "FP")
    errors.join(df[features], on="row").to_csv(T / "errors.csv", index=False)
    imp = (
        read("importance")
        .groupby(["model", "feature"])[["drop", "coefficient", "shap"]]
        .mean()
    )
    imp.to_csv(T / "importance_mean.csv")

    effects = read("effects")
    eff = (
        effects.groupby(["factor", "level"], sort=False)[["snr", "delta", "chosen"]]
        .mean()
        .reset_index()
    )
    eff["rank"] = eff.delta.rank(method="dense", ascending=False)
    eff.to_csv(T / "ranking.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for a, (name, g) in zip(axes, eff.groupby("factor")):
        a.plot(g.level, g.snr, "o-")
        a.set_title(name)
        a.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Inner S/N (dB)")
    save("effects")
    search = read("search")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m, a in zip(["L9", "TPE"], axes):
        z = search[search.model == m]
        for k, g in z.groupby("fold"):
            a.plot(range(1, len(g) + 1), 100 * g.validation.cummax(), alpha=0.75)
        a.set(
            title=m, xlabel="Candidate number", ylabel="Best inner accuracy so far (%)"
        )
    save("search")
    means = b.groupby("model").accuracy.mean().sort_values() * 100
    for name, names in [
        ("models", list(means.index)),
        (
            "selection",
            [m for m in means.index if m.startswith("FS ") or m == "Logistic"],
        ),
        ("ablation", [m for m in means.index if "ANN" in m]),
    ]:
        fig, a = plt.subplots(figsize=(9, 0.28 * len(names) + 1.5))
        for i, m in enumerate(names):
            a.scatter(
                b[b.model == m].accuracy * 100,
                [i] * len(folds),
                alpha=0.4,
                s=15,
                color="#176884",
            )
            a.scatter(means[m], i, color="#D66334", marker="D", s=25)
        a.set(
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="Outer accuracy (%)    /    blue folds     •     orange mean",
        )
        a.grid(axis="x", alpha=0.18)
        save(name)
    fig, a = plt.subplots(figsize=(8, 3.8))
    a.scatter([98.8, 98.7], [0, 1], label="Published", marker="D")
    for name in ["SCG", "Adam", "Tuned ANN", "ANN reference"]:
        z = summary[summary.model == name]
        a.scatter(
            z.accuracy * 100,
            z.protocol.map({"A repeats": 0, "A folds": 1, "B folds": 2}),
            label=name,
        )
    a.set(
        yticks=[0, 1, 2],
        yticklabels=["Repeated", "Fixed CV", "B outer"],
        xlabel="Mean accuracy (%)",
        ylim=(-0.5, 2.5),
    )
    a.legend(bbox_to_anchor=(1, 1))
    save("comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m, a in zip(["Tuned ANN", "Quadratic SVM"], axes):
        z = imp.loc[m]["drop"].nlargest(8).sort_values()
        a.barh(z.index, z * 100)
        a.set(title=m, xlabel="Accuracy loss (percentage points)")
    save("importance")


if __name__ == "__main__":
    eda()
    article()
    summarize()
