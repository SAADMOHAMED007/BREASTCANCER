"""Second exploratory follow-up: complementary trees and inner meta-selection.

Requires results/followup/search.csv. Candidate choices are from the
outer-training-only inner validation scores, never outer labels.
"""
from followup import X, y, folds, ROOT, metrics, library, margin, preprocessing
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import OptimizeWarning
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import os, warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Unknown solver options: iprint", category=OptimizeWarning)

def evaluate(k, tr, te, search):
    x, t = X[tr], y[tr]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, t))
    rows, preds, choices = [], [], []
    oof_cols, te_cols, names = [], [], []

    def record(name, values, threshold=0):
        pred = (values > threshold).astype(int)
        rows.append(dict(model=name, fold=k, **metrics(y[te], values, pred)))
        preds.extend(dict(model=name, fold=k, row=int(i), target=int(y[i]),
                          prediction=int(p), score=float(s)) for i,p,s in zip(te,pred,values))

    def generate(name, m):
        oof = np.empty(len(t))
        for a,b in inner:
            fitted = clone(m).fit(x[a], t[a])
            oof[b] = margin(fitted, x[b])
        test = margin(clone(m).fit(x,t), X[te])
        scale = max(np.std(oof), 1e-12)
        names.append(name)
        oof_cols.append(oof/scale)
        te_cols.append(test/scale)

    for name, candidates in library().items():
        subset = search[(search.fold == k) & (search.family == name)]
        j = int(subset.sort_values(["inner_accuracy", "candidate"], ascending=[False, True]).iloc[0].candidate)
        generate(name, candidates[j])

    additional = {
        "fixed Extra trees": ExtraTreesClassifier(n_estimators=150, random_state=0,n_jobs=1),
        "fixed Random forest": RandomForestClassifier(n_estimators=150,random_state=0,n_jobs=1),
        "fixed Gradient boosting": GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=0),
        "fixed Quadratic SVM": make_pipeline(StandardScaler(), SVC(kernel="poly", degree=2,coef0=1)),
        "fixed Original LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "fixed Original ANN": make_pipeline(StandardScaler(),MLPClassifier((15,),activation="logistic",alpha=.1,solver="lbfgs",max_iter=500,random_state=0)),
    }
    for kind in ("raw","log","power"):
        for n in (5, 15, 25):
            additional[f"{kind} selected poly {n}"] = make_pipeline(preprocessing(kind),SelectKBest(f_classif,k=n),SVC(kernel="poly", degree=2,coef0=1))
    for name, m in additional.items():
        generate(name,m)
    oof, test = np.column_stack(oof_cols), np.column_stack(te_cols)

    # Fixed meta-model settings; no weights or thresholds are fitted on outer labels.
    meta_cv = list(StratifiedKFold(5,shuffle=True,random_state=17).split(oof,t))
    candidates = [LogisticRegression(C=c,max_iter=2000) for c in (.03,.1,.3,1,3,10)]
    candidates += [SVC(kernel="linear",C=c) for c in (.1,1,10)]
    candidates += [SVC(kernel="rbf",C=c,gamma="scale") for c in (.1,1,10)]
    best = None
    thresholds = [0,-.1,.1,-.25,.25,-.5,.5]
    for j, m in enumerate(candidates):
        meta_oof = cross_val_predict(m,oof,t,cv=meta_cv,method="decision_function")
        # normalize using meta OOF scale, allowing a small bounded threshold search
        scale = max(np.std(meta_oof),1e-12)
        v = meta_oof/scale
        # Ordinary fixed decision rule and optional inner-only threshold selection
        threshold = max(thresholds,key=lambda z: np.mean((v>z)==t))
        acc = np.mean((v>threshold)==t)
        fitted = clone(m).fit(oof,t)
        outer = fitted.decision_function(test)/scale
        record(f"Diverse stack {j} fixed",outer)
        record(f"Diverse stack {j} inner threshold",outer,threshold)
        choices.append(dict(fold=k,candidate=j,threshold=threshold,inner_accuracy=acc,parameters=repr(m)))
        if best is None or acc > best[0]:
            best = (acc,outer,threshold)
    record("Diverse stack inner-selected",best[1],best[2])
    print("Completed diverse fold", k, flush=True)
    return rows,preds,choices

def run():
    assert len(folds)==10
    dest = ROOT/"results"/"followup_ensemble"
    dest.mkdir(parents=True,exist_ok=True)
    search = pd.read_csv(ROOT/"results"/"followup"/"search.csv")
    runs = Parallel(n_jobs=int(os.getenv("JOBS","4")))(
        delayed(evaluate)(k,tr,te,search) for k,(tr,te) in enumerate(folds))
    scores,preds,choices = [pd.DataFrame([r for run in runs for r in run[i]]) for i in range(3)]
    for name,frame in zip(("scores","predictions","search"),(scores,preds,choices)):
        frame.to_csv(dest/(name+".csv"),index=False)
    g = scores.groupby("model")
    summary = g[["accuracy","sensitivity","specificity","f1","auc"]].mean()
    summary["sd"] = g.accuracy.std()
    summary = summary.join(g[["tn","fp","fn","tp"]].sum())
    summary["correct"] = summary.tn+summary.tp
    summary["pooled_accuracy"] = summary.correct/len(y)
    summary["gain_pp"] = 100*(summary.accuracy-.9824248120300751)
    summary.sort_values("accuracy",ascending=False).to_csv(dest/"comparison.csv")
    print(summary.sort_values("accuracy",ascending=False)[["accuracy","correct","fp","fn","gain_pp"]].to_string())

if __name__ == "__main__":
    run()
