"""Consolidate the exploratory follow-ups without altering frozen study tables."""
from core import ROOT, X, y, folds, metrics
import numpy as np
import pandas as pd

def build():
    dest=ROOT/"results"/"tables"
    baseline=pd.read_csv(dest/"comparison.csv").query("model=='Stack' and protocol=='B folds'").iloc[0]
    all_frames=[]
    for name in ("extension","followup","followup_ensemble","followup_regularized","followup_consensus","stability"):
        path=ROOT/"results"/name/"comparison.csv"
        if not path.exists():
            continue
        frame=pd.read_csv(path).assign(experiment=name)
        frame["correct"]=frame.tn+frame.tp
        frame["errors"]=frame.fp+frame.fn
        frame["gain_pp"]=100*(frame.accuracy-baseline.accuracy)
        all_frames.append(frame)
    data=pd.concat(all_frames,ignore_index=True).sort_values(["accuracy","fn","experiment","model"],ascending=[False,True,True,True])
    data.to_csv(dest/"followup_comparison.csv",index=False)
    highlights = [dict(stage="Original stack", accuracy=baseline.accuracy, sensitivity=baseline.sensitivity, specificity=baseline.specificity, f1=baseline.f1, auc=baseline.auc, sd=baseline.sd, tn=baseline.tn,fp=baseline.fp,fn=baseline.fn,tp=baseline.tp,correct=baseline.tn+baseline.tp,errors=baseline.fp+baseline.fn,gain_pp=0)]
    for exp,model,stage in [("followup","Expanded stack C=1","Expanded stack"),("stability","Smoothed vote","Smoothed vote"),("stability","Smoothed stack (unweighted)","Smoothed stack")]:
        r=data.query("experiment==@exp and model==@model").iloc[0]
        highlights.append(dict(stage=stage,**{k:r[k] for k in highlights[0] if k!="stage"}))
    h=pd.DataFrame(highlights)
    h.to_csv(dest/"followup_highlights.csv",index=False)
    best=h.iloc[-1]
    assert best.accuracy>=baseline.accuracy+.0047
    print(h[["stage","accuracy","correct","errors","gain_pp"]].to_string(index=False))
    print(f"Consolidated {len(data)} exploratory procedures.")
    return h

if __name__=="__main__":
    build()
