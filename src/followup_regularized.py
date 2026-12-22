"""Third bounded exploratory follow-up: regularization and variance reduction."""
from followup import X,y,folds,ROOT,metrics,preprocessing,margin
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import OptimizeWarning
from joblib import Parallel,delayed
import numpy as np, pandas as pd, os, warnings

warnings.filterwarnings("ignore",category=ConvergenceWarning)
warnings.filterwarnings("ignore",message="Unknown solver options: iprint",category=OptimizeWarning)

class PartialWhitening(TransformerMixin,BaseEstimator):
    def __init__(self,power=.25):
        self.power=power
    def fit(self,X,y=None):
        self.pca_=PCA().fit(X)
        return self
    def transform(self,X):
        return self.pca_.transform(X)/np.maximum(self.pca_.explained_variance_,.05)**self.power

def families():
    out={}
    for kind in ("raw","log","power","relative"):
        p=preprocessing(kind)
        out[kind+" interaction LR"]=[
            make_pipeline(clone(p),SelectKBest(f_classif,k=k),PolynomialFeatures(2,include_bias=False),
                          StandardScaler(),LogisticRegression(C=c,max_iter=2000))
            for k in (10,20,"all") for c in (.01,.1,1)
        ]
        out[kind+" interaction ridge"]=[
            make_pipeline(clone(p),SelectKBest(f_classif,k=k),PolynomialFeatures(2,include_bias=False),
                          StandardScaler(),RidgeClassifier(alpha=a))
            for k in (10,20,"all") for a in (10,100,1000)
        ]
        out[kind+" decorrelated SVM"]=[
            make_pipeline(clone(p),PartialWhitening(w),SVC(kernel=kernel,degree=2,coef0=1,C=c))
            for w in (.15,.3,.5) for kernel in ("poly","rbf") for c in (1,10)
        ]
    for kind in ("raw","log","power"):
        p=preprocessing(kind)
        out[kind+" multi-seed ANN"]=[
            make_pipeline(clone(p),VotingClassifier(
                [(str(seed),MLPClassifier((15,),activation=activation,alpha=a,solver="lbfgs",max_iter=500,random_state=seed))
                 for seed in (0,1,2,3,4)],voting="soft"))
            for activation in ("logistic","tanh") for a in (.1,1)
        ]
    return out

def evaluate(k,tr,te):
    x,t=X[tr],y[tr]
    inner=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x,t))
    rows,preds,search=[],[],[]
    cols, oof_cols = {}, {}
    def record(name,s):
        pred=(s>0).astype(int)
        rows.append(dict(model=name,fold=k,**metrics(y[te],s,pred)))
        preds.extend(dict(model=name,fold=k,row=int(i),target=int(y[i]),prediction=int(p),score=float(v))
                     for i,p,v in zip(te,pred,s))
    for name,candidates in families().items():
        best=None
        for j,m in enumerate(candidates):
            oof=np.empty(len(t))
            for a,b in inner:
                oof[b]=margin(clone(m).fit(x[a],t[a]),x[b])
            acc=np.mean((oof>0)==t)
            search.append(dict(fold=k,family=name,candidate=j,inner_accuracy=acc,parameters=repr(m)))
            if best is None or acc>best[0]:
                best=(acc,j,oof)
        acc,j,oof=best
        s=margin(clone(candidates[j]).fit(x,t),X[te])
        record(name,s)
        scale=max(np.std(oof),1e-12)
        cols[name]=s/scale
        oof_cols[name]=oof/scale
    for family in ("interaction LR","interaction ridge","decorrelated SVM","multi-seed ANN"):
        record(family+" ensemble",np.mean([v for n,v in cols.items() if n.endswith(family)],axis=0))
    a=np.column_stack(list(oof_cols.values()))
    b=np.column_stack(list(cols.values()))
    for c in (.1,1,10):
        record("Regularized stack C="+str(c),LogisticRegression(C=c,max_iter=2000).fit(a,t).decision_function(b))
    record("Regularized margin ensemble",b.mean(axis=1))
    print("Completed regularization fold",k,flush=True)
    return rows,preds,search

def run():
    assert len(folds)==10
    dest=ROOT/"results"/"followup_regularized"
    dest.mkdir(exist_ok=True,parents=True)
    runs=Parallel(n_jobs=int(os.getenv("JOBS","4")))(delayed(evaluate)(k,tr,te) for k,(tr,te) in enumerate(folds))
    scores,preds,search=[pd.DataFrame([r for run in runs for r in run[i]]) for i in range(3)]
    for n,f in zip(("scores","predictions","search"),(scores,preds,search)):
        f.to_csv(dest/(n+".csv"),index=False)
    g=scores.groupby("model")
    s=g[["accuracy","sensitivity","specificity","f1","auc"]].mean()
    s["sd"]=g.accuracy.std()
    s=s.join(g[["tn","fp","fn","tp"]].sum())
    s["correct"]=s.tn+s.tp
    s["pooled_accuracy"]=s.correct/len(y)
    s["gain_pp"]=100*(s.accuracy-.9824248120300751)
    s=s.sort_values("accuracy",ascending=False)
    s.to_csv(dest/"comparison.csv")
    print(s[["accuracy","correct","fp","fn","gain_pp"]].to_string())
if __name__=="__main__":
    run()
