"""Post-study stability and class-balance extension, with matched outer folds.

This second-stage experiment is exploratory because the benchmark has already
been evaluated. All parameters and thresholds are fitted on outer training data.
"""
from followup import library, margin
from core import X,y,folds,ROOT,metrics
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import OptimizeWarning
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import warnings

def evaluate(k):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint", category=OptimizeWarning)
    tr,te = folds[k]
    x,t = X[tr],y[tr]
    inner = list(StratifiedKFold(5,shuffle=True,random_state=42).split(x,t))
    rows, preds, choices = [], [], []
    singles, single_test, averaged, averaged_test, vote_oof, vote_test = [], [], [], [], [], []
    for family, candidates in library().items():
        ranked = []
        for j, est in enumerate(candidates):
            oof = np.empty(len(tr))
            for a,b in inner:
                oof[b] = margin(clone(est).fit(x[a],t[a]),x[b])
            ranked.append((np.mean((oof>0)==t),j,oof))
        ranked.sort(key=lambda v:(-v[0],v[1]))
        kept = ranked[:3]
        z, zz = [], []
        for acc,j,oof in kept:
            scale = max(np.std(oof), 1e-12)
            tst = margin(clone(candidates[j]).fit(x,t),X[te])
            z.append(oof/scale)
            zz.append(tst/scale)
            choices.append(dict(fold=k,family=family,candidate=j,inner_accuracy=acc,parameters=repr(candidates[j])))
        singles.append(z[0])
        single_test.append(zz[0])
        averaged.append(np.mean(z,axis=0))
        averaged_test.append(np.mean(zz,axis=0))
        vote_oof.append(np.mean(np.asarray(z)>0,axis=0))
        vote_test.append(np.mean(np.asarray(zz)>0,axis=0))
    def record(model,score,threshold=0):
        pred = (score>threshold).astype(int)
        rows.append(dict(model=model,fold=k,threshold=threshold,**metrics(y[te],score,pred)))
        preds.extend(dict(model=model,fold=k,row=int(i),target=int(y[i]),prediction=int(p),score=float(s)) for i,p,s in zip(te,pred,score))
    for name,z,zz in [("Single",singles,single_test),("Smoothed",averaged,averaged_test)]:
        z,zz = np.column_stack(z),np.column_stack(zz)
        for weighting in (None,"balanced"):
            m = LogisticRegression(C=1,class_weight=weighting,max_iter=2000)
            label = f"{name} stack ({weighting or 'unweighted'})"
            test = margin(clone(m).fit(z,t),zz)
            record(label,test)
            # Tune intercept offset via cross-fitted meta scores in training only.
            # Base OOF features use outer-training rows exclusively; the outer
            # evaluation remains isolated even though meta inputs share base fits.
            meta_oof = cross_val_predict(m,z,t,cv=inner,method="decision_function")
            thresholds = [0,-.15,.15,-.3,.3,-.6,.6]
            threshold = max(thresholds,key=lambda q:np.mean((meta_oof>q)==t))
            record(label+" threshold",test,threshold)
    v,vt = np.mean(vote_oof,axis=0),np.mean(vote_test,axis=0)
    record("Smoothed vote",vt,.5)
    thresholds = [.5,.45,.55,.4,.6]
    threshold = max(thresholds,key=lambda q:np.mean((v>q)==t))
    record("Smoothed vote threshold",vt,threshold)
    print(f"Stability fold {k} complete",flush=True)
    return rows,preds,choices

def main():
    assert len(folds)==10
    dest = ROOT/"results"/"stability"
    dest.mkdir(exist_ok=True)
    parts = Parallel(n_jobs=4)(delayed(evaluate)(k) for k in range(10))
    for i, name in enumerate(["scores","predictions","choices"]):
        pd.DataFrame([r for part in parts for r in part[i]]).to_csv(dest/(name+".csv"),index=False)
    scores=pd.read_csv(dest/"scores.csv")
    g=scores.groupby("model")
    s=g[["accuracy","sensitivity","specificity","f1","auc"]].mean().join(g[["tn","fp","fn","tp"]].sum())
    s["sd"]=g.accuracy.std()
    s["errors"]=s.fp+s.fn
    s["pooled_accuracy"]=(s.tn+s.tp)/len(y)
    s=s.sort_values("accuracy",ascending=False)
    s.to_csv(dest/"comparison.csv")
    print(s.to_string())
if __name__=="__main__":
    main()
