"""Verify every new outer metric from saved predictions and fixed split indices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from core import ROOT, X, y, folds, metrics
import numpy as np
import pandas as pd

def check(directory):
    scores = pd.read_csv(directory/"scores.csv").set_index(["model","fold"])
    preds = pd.read_csv(directory/"predictions.csv")
    summary = pd.read_csv(directory/"comparison.csv").set_index("model")
    assert len(folds)==10
    for name, group in preds.groupby("model"):
        assert sorted(group.row)==list(range(len(y)))
        for fold, p in group.groupby("fold"):
            assert np.array_equal(p.row.to_numpy(),folds[fold][1])
            assert np.array_equal(p.target.to_numpy(),y[p.row.to_numpy()])
            actual = metrics(p.target.to_numpy(),p.score.to_numpy(),p.prediction.to_numpy())
            for key, val in actual.items():
                assert np.isclose(val,scores.loc[(name,fold),key]),(name,fold,key)
        assert np.isclose(summary.loc[name,"accuracy"],scores.loc[name,"accuracy"].mean())
        for key in ("tn","fp","fn","tp"):
            assert summary.loc[name,key]==scores.loc[name,key].sum()
        assert np.isclose(summary.loc[name,"pooled_accuracy"],np.mean(group.target==group.prediction))
    print(f"{directory.name}: verified all predictions and metrics for {preds.model.nunique()} models.")

for name in ("extension","followup","stability"):
    check(ROOT/"results"/name)
original = pd.read_csv(ROOT/"results"/"tables"/"comparison.csv")
baseline = original.loc[original.model=="Stack","accuracy"].iloc[0]
result = pd.read_csv(ROOT/"results"/"stability"/"comparison.csv")
best = result[result.model=="Smoothed stack (unweighted)"].iloc[0]
assert best.accuracy >= baseline+.0047 and best.accuracy > .987
assert best.fp+best.fn == 7 and best.tp+best.tn == 562
print(f"Confirmed {best.accuracy:.4%}; gain {(best.accuracy-baseline)*100:.4f} percentage points; 562/569 correct.")
