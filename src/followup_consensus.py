"""Final consensus: equal hard vote across the three fixed C=1 logistic stacks.

No outer labels or scores are used to select weights or tune the vote.
This is an exploratory, post-study combination, not an independent test.
"""
from core import ROOT,y,folds,metrics
import numpy as np,pandas as pd

def run():
    specs=[
        ("followup","Expanded stack C=1"),
        ("followup_ensemble","Diverse stack 3 fixed"),
        ("followup_regularized","Regularized stack C=1"),
    ]
    columns=[]
    for directory,model in specs:
        p=pd.read_csv(ROOT/"results"/directory/"predictions.csv")
        p=p[p.model==model].sort_values("row")
        assert np.array_equal(p.row,np.arange(len(y)))
        columns.append(p.prediction.to_numpy())
    vote=np.mean(columns,axis=0)
    pred=(vote>.5).astype(int)
    rows,predictions=[],[]
    name="Consensus of three C=1 stacks"
    for k,(_,te) in enumerate(folds):
        rows.append(dict(model=name,fold=k,**metrics(y[te],vote[te],pred[te])))
        predictions.extend(dict(model=name,fold=k,row=int(i),target=int(y[i]),
                               prediction=int(pred[i]),score=vote[i]) for i in te)
    scores=pd.DataFrame(rows)
    g=scores.groupby("model")
    s=g[["accuracy","sensitivity","specificity","f1","auc"]].mean()
    s["sd"]=g.accuracy.std()
    s=s.join(g[["tn","fp","fn","tp"]].sum())
    s["correct"]=s.tn+s.tp
    s["pooled_accuracy"]=s.correct/len(y)
    s["gain_pp"]=100*(s.accuracy-.9824248120300751)
    dest=ROOT/"results"/"followup_consensus"
    dest.mkdir(exist_ok=True)
    scores.to_csv(dest/"scores.csv",index=False)
    pd.DataFrame(predictions).to_csv(dest/"predictions.csv",index=False)
    s.to_csv(dest/"comparison.csv")
    print(s.to_string())

if __name__=="__main__":
    run()
