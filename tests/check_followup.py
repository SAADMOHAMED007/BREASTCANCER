"""Verify follow-up outputs against held-out row indices and actual labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core import X, y, folds, ROOT, metrics
import pandas as pd
import numpy as np

base = pd.read_csv(ROOT/"results/tables/comparison.csv")
reference = base.query("model == 'Stack' and protocol == 'B folds'").accuracy.item()
for name in ("followup", "followup_ensemble", "followup_regularized", "followup_consensus"):
    directory = ROOT/"results"/name
    if not (directory/"comparison.csv").is_file():
        continue
    scores = pd.read_csv(directory/"scores.csv").set_index(["model", "fold"])
    predictions = pd.read_csv(directory/"predictions.csv")
    summary = pd.read_csv(directory/"comparison.csv").set_index("model")
    for model, all_predictions in predictions.groupby("model"):
        assert sorted(all_predictions.row) == list(range(len(y)))
        for k, group in all_predictions.groupby("fold"):
            assert np.array_equal(group.row, folds[k][1])
            assert np.array_equal(group.target, y[group.row])
            for metric, value in metrics(group.target.to_numpy(), group.score.to_numpy(),
                                         group.prediction.to_numpy()).items():
                assert np.isclose(scores.loc[(model,k),metric], value)
        assert np.isclose(summary.loc[model,"accuracy"],scores.loc[model].accuracy.mean())
        assert summary.loc[model,"correct"] == (all_predictions.target == all_predictions.prediction).sum()
        assert np.isclose(summary.loc[model,"gain_pp"],100*(summary.loc[model,"accuracy"]-reference))
    print(name, ": verified",len(summary),"procedures, all 569 out-of-fold predictions each.")
