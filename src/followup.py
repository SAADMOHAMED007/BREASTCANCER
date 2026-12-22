"""Exploratory follow-up to the frozen WDBC experiment.

Matched outer folds, train-only preprocessing and inner-only model selection.
This is a post-study extension, not independent validation.
"""
from core import X, y, folds, ROOT, metrics
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from scipy.optimize import OptimizeWarning
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import os
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Unknown solver options: iprint", category=OptimizeWarning)


class Morphology(TransformerMixin, BaseEstimator):
    """Transform right-skewed measurements; optionally add relative morphology."""
    def __init__(self, kind="log"):
        self.kind = kind

    def fit(self, X, y=None):
        self.scale_ = np.maximum(np.median(X, axis=0), 1e-12)
        return self

    def transform(self, X):
        z = X / self.scale_
        log = np.log1p(z)
        if self.kind == "log":
            return log
        if self.kind == "sqrt":
            return np.sqrt(z)
        if self.kind == "mixed":
            return np.column_stack([z, log, np.sqrt(z)])
        # Relative standard error and worst-to-mean variation, using
        # original measurement units and a training-derived stabilizer.
        mean, se, worst = X[:, :10], X[:, 10:20], X[:, 20:]
        denominator = mean + .01 * self.scale_[:10]
        relative = np.column_stack([se / denominator, worst / denominator])
        return np.column_stack([log, np.log1p(relative)])


def preprocessing(kind):
    if kind == "raw":
        return StandardScaler()
    if kind == "power":
        return PowerTransformer()
    if kind == "rank":
        return QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=0)
    return make_pipeline(Morphology(kind), StandardScaler())


def library():
    """Fixed candidate grid, evaluated separately within each outer training set."""
    families = {}
    for kind in ("raw", "log", "sqrt", "power", "rank", "mixed", "relative"):
        p = preprocessing(kind)
        for name, estimators in {
            "SVM": [SVC(kernel="poly", degree=d, coef0=1, C=c) for d in (2, 3) for c in (.25, 1, 4)]
                   + [SVC(kernel="rbf", gamma=g, C=c) for g in (.01, "scale") for c in (1, 10, 40)],
            "LR": [LogisticRegression(C=c, max_iter=2000) for c in (.1, 1, 10, 100)],
            "Selected LR": [make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(C=c, max_iter=2000))
                            for k in (10, 20) for c in (1, 10)],
        }.items():
            families[f"{kind} {name}"] = [make_pipeline(clone(p), m) for m in estimators]
    for kind in ("raw", "log", "power", "relative"):
        p = preprocessing(kind)
        families[f"{kind} QDA"] = [
            make_pipeline(clone(p), QuadraticDiscriminantAnalysis(reg_param=r))
            for r in (.05, .15, .35, .6)
        ]
        families[f"{kind} ANN"] = [
            make_pipeline(clone(p), MLPClassifier(hidden_layer_sizes=(15,), activation=a,
                                        alpha=alpha, solver="lbfgs", max_iter=500, random_state=0))
            for a in ("logistic", "tanh") for alpha in (.1, 1)
        ]
    return families


def margin(model, x):
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x)).ravel()
    p = model.predict_proba(x)[:, 1].clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def evaluate(k, tr, te):
    x, t = X[tr], y[tr]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, t))
    preds, scores, search = [], [], []
    oof_columns, test_columns, inner_acc, names = [], [], [], []

    def record(name, values, threshold=0):
        pred = (values > threshold).astype(int)
        scores.append(dict(model=name, fold=k, **metrics(y[te], values, pred)))
        preds.extend(dict(model=name, fold=k, row=int(i), target=int(y[i]),
                          prediction=int(p), score=float(s)) for i,p,s in zip(te,pred,values))

    for family, candidates in library().items():
        candidate_scores = []
        for j, model in enumerate(candidates):
            oof = np.empty(len(tr))
            for a,b in inner:
                fitted = clone(model).fit(x[a], t[a])
                oof[b] = margin(fitted, x[b])
            acc = np.mean((oof > 0) == t)
            candidate_scores.append((acc, j, oof))
            search.append(dict(fold=k, family=family, candidate=j,
                               inner_accuracy=acc, parameters=repr(model)))
        acc, j, oof = max(candidate_scores, key=lambda v: (v[0], -v[1]))
        fitted = clone(candidates[j]).fit(x, t)
        test = margin(fitted, X[te])
        record(family, test)
        # Scale each margin with training-only statistics to combine classifiers.
        scale = max(np.std(oof), 1e-12)
        oof_columns.append(oof / scale)
        test_columns.append(test / scale)
        inner_acc.append(acc)
        names.append(family)

    oof = np.column_stack(oof_columns)
    test = np.column_stack(test_columns)
    order = np.argsort(-np.array(inner_acc), kind="stable")
    record("Inner-selected family", test[:, order[0]])
    for top in (3, 5, 10, len(names)):
        ids = order[:top]
        record(f"Margin ensemble top {top}", test[:, ids].mean(axis=1))
        record(f"Vote ensemble top {top}", (test[:, ids] > 0).mean(axis=1) - .5)
    for c in (.01, .1, 1):
        meta = LogisticRegression(C=c, max_iter=2000).fit(oof, t)
        record(f"Expanded stack C={c}", meta.decision_function(test))
    for kind in ("SVM", "LR", "ANN"):
        ids = [i for i,n in enumerate(names) if n.endswith(" " + kind)]
        record(f"{kind} transform ensemble", test[:, ids].mean(axis=1))
    print("Completed matched fold", k, flush=True)
    return scores, preds, search


def run():
    assert len(folds) == 10, "Follow-up must use the full fixed 10-fold protocol."
    dest = ROOT / "results" / "followup"
    dest.mkdir(parents=True, exist_ok=True)
    runs = Parallel(n_jobs=int(os.getenv("JOBS", "4")))(
        delayed(evaluate)(k, tr, te) for k, (tr, te) in enumerate(folds))
    scores, preds, search = [pd.DataFrame([r for run in runs for r in run[i]]) for i in range(3)]
    for name, frame in zip(("scores", "predictions", "search"), (scores, preds, search)):
        frame.to_csv(dest / (name + ".csv"), index=False)
    grouped = scores.groupby("model")
    summary = grouped[["accuracy", "sensitivity", "specificity", "f1", "auc"]].mean()
    summary["sd"] = grouped.accuracy.std()
    summary = summary.join(grouped[["tn", "fp", "fn", "tp"]].sum())
    summary["correct"] = summary.tn + summary.tp
    summary["pooled_accuracy"] = summary.correct / len(y)
    summary["gain_pp"] = 100 * (summary.accuracy - .9824248120300751)
    summary = summary.sort_values("accuracy", ascending=False)
    summary.to_csv(dest / "comparison.csv")
    print(summary[["accuracy","correct","fp","fn","gain_pp"]].to_string())

if __name__ == "__main__":
    run()
