"""Exploratory follow-up; never selects parameters on outer test labels."""
from core import X, y, folds, ROOT, metrics, FAST
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from joblib import Parallel, delayed
import warnings
from sklearn.exceptions import ConvergenceWarning

class Morphology(TransformerMixin, BaseEstimator):
    """Use training medians for stable logs even with zero-valued measures."""
    def __init__(self, mode="log"):
        self.mode = mode
    def fit(self, X, y=None):
        self.scale_ = np.median(X, axis=0)
        self.scale_[self.scale_ <= 0] = 1
        return self
    def transform(self, X):
        z = np.log1p(X / self.scale_)
        if self.mode == "log":
            return z
        if self.mode == "relative":
            return np.c_[z, z[:, 10:20] - z[:, :10], z[:, 20:] - z[:, :10]]
        if self.mode == "mixed":
            return np.c_[X, z]
        raise ValueError(self.mode)

def preprocessing(mode):
    if mode == "raw":
        return [StandardScaler()]
    if mode == "power":
        return [PowerTransformer(method="yeo-johnson")]
    return [Morphology(mode), StandardScaler()]

def candidates():
    library = {}
    for mode in ["raw", "log", "power", "relative", "mixed"]:
        group = []
        # Fixed search budget, the same in every outer fold.
        for kernel, Cs in [("linear", [.1,1,10]), ("poly", [.25,1,4,16]), ("rbf", [1,5,25])]:
            for C in Cs:
                for degree in ([2,3] if kernel == "poly" else [2]):
                    p = dict(kernel=kernel, C=C, degree=degree, coef0=1, gamma="scale")
                    group.append((f"{mode} SVM {p}", make_pipeline(*preprocessing(mode), SVC(**p))))
        for C in [.1,1,10,100]:
            group.append((f"{mode} LR C={C}", make_pipeline(*preprocessing(mode), LogisticRegression(C=C,max_iter=3000))))
        library[mode] = group
    library["QDA"] = [(f"{mode} QDA reg={r}", make_pipeline(*preprocessing(mode),QuadraticDiscriminantAnalysis(reg_param=r))) for mode in ["raw","log","power"] for r in [.05,.15,.3,.6]]
    library["ANN"] = [(f"{mode} ANN alpha={a}", make_pipeline(*preprocessing(mode),MLPClassifier(hidden_layer_sizes=(15,), activation="logistic", solver="lbfgs", alpha=a, random_state=0,max_iter=500))) for mode in ["log","power","relative"] for a in [.1,1,10]]
    return library

def margins(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:,1] - .5

def evaluate(k):
    # Training data is the only input to the search.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    tr, te = folds[k]
    x,t = X[tr],y[tr]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x,t))
    rows,preds,search = [],[],[]
    selected = {}
    for family, group in candidates().items():
        best = None
        for name, est in group:
            inner_scores = []
            out = np.empty(len(t))
            for a,b in inner:
                m = clone(est).fit(x[a],t[a])
                out[b] = margins(m,x[b])
                inner_scores.append(np.mean((out[b]>0)==t[b]))
            val = np.mean(inner_scores)
            search.append(dict(fold=k, family=family, candidate=name, accuracy=val, inner_scores=json.dumps(inner_scores)))
            # First in deterministic order wins ties.
            if best is None or val > best[0]:
                best = (val,name,est,out)
        val,name,est,out = best
        selected[family] = (val,name,est,out)
    def record(name, score, choice):
        label = (score>0).astype(int)
        rows.append(dict(fold=k,model=name,choice=choice,**metrics(y[te],score,label)))
        preds.extend(dict(fold=k,model=name,row=int(i),target=int(y[i]),prediction=int(p),score=float(s)) for i,p,s in zip(te,label,score))
    test_scores = {}
    for family,(val,name,est,out) in selected.items():
        score = margins(clone(est).fit(x,t),X[te])
        test_scores[family] = score
        record("Nested "+family,score,name)
    # Fixed equal-vote aggregation across seven independently selected families.
    all_names = list(selected)
    record("Nested family vote", np.mean([(test_scores[n]>0).astype(float) for n in all_names],axis=0)-.5, str(all_names))
    # Select the two best families on inner predictions and the next best distinct
    # family, then vote; no outer-test model choice.
    ranked = sorted(all_names,key=lambda n: -selected[n][0])
    top = ranked[:3]
    record("Nested top-three vote", np.mean([(test_scores[n]>0).astype(float) for n in top],axis=0)-.5,str(top))
    record("Nested family selector",test_scores[ranked[0]], selected[ranked[0]][1])
    # Average normalized decision margins; normalization fitted to inner OOF margins.
    scale = {n:max(np.std(selected[n][3]),1e-8) for n in all_names}
    record("Nested margin ensemble",np.mean([test_scores[n]/scale[n] for n in all_names],axis=0),str(all_names))
    print(f"Extension fold {k} complete",flush=True)
    return rows,preds,search

def main():
    if FAST:
        raise RuntimeError("Run extension without MODE=fast")
    if len(folds) != 10:
        raise RuntimeError("Ten outer folds required")
    output = ROOT / "results" / "extension"
    output.mkdir(exist_ok=True)
    parts = Parallel(n_jobs=4)(delayed(evaluate)(k) for k in range(len(folds)))
    for i,file in enumerate(["scores","predictions","search"]):
        pd.DataFrame([row for part in parts for row in part[i]]).to_csv(output/(file+".csv"),index=False)
    scores = pd.read_csv(output/"scores.csv")
    summary = scores.groupby("model").agg(accuracy=("accuracy","mean"),sd=("accuracy","std"),sensitivity=("sensitivity","mean"),specificity=("specificity","mean"),f1=("f1","mean"),auc=("auc","mean"),tn=("tn","sum"),fp=("fp","sum"),fn=("fn","sum"),tp=("tp","sum")).reset_index()
    summary["errors"] = summary.fp + summary.fn
    summary["pooled_accuracy"] = (summary.tp+summary.tn)/len(y)
    summary = summary.sort_values("accuracy",ascending=False)
    summary.to_csv(output/"comparison.csv",index=False)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
