"""Exploratory paired comparison of saved out-of-fold decisions.

No models are retrained and no saved experimental data are modified.
The p-values/intervals are descriptive: CV predictions share training data
and the winning method was selected after exploring the same WDBC cohort.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

ROOT = Path(__file__).resolve().parents[1]

def compare(label, previous, current):
    key = ["row", "fold", "target"]
    assert len(previous) == len(current) == 569
    assert previous.row.nunique() == current.row.nunique() == 569
    data = previous.merge(current, on=key, validate="one_to_one", suffixes=("_old", "_new"))
    assert len(data) == 569
    data["old_correct"] = (data.prediction_old == data.target).astype(int)
    data["new_correct"] = (data.prediction_new == data.target).astype(int)
    data["difference"] = data.new_correct - data.old_correct
    improved = int((data.difference == 1).sum())
    regressed = int((data.difference == -1).sum())
    both_correct = int(((data.old_correct == 1) & (data.new_correct == 1)).sum())
    both_wrong = int(((data.old_correct == 0) & (data.new_correct == 0)).sum())
    folds = data.groupby("fold").agg(n=("difference", "size"), d=("difference", "mean"))
    n = len(folds)
    ratio = float((folds.n / (len(data) - folds.n)).mean())
    delta = folds.d.mean()
    sd = folds.d.std(ddof=1)
    se = np.sqrt((1/n + ratio) * sd**2)
    corrected_t = delta / se
    ci = 100 * (delta + np.array([-1, 1]) * t.ppf(.975, n-1) * se)
    p_mcnemar = binomtest(improved, improved + regressed, .5).pvalue if improved + regressed else 1.0
    p_corrected = 2 * t.sf(abs(corrected_t), n-1)
    # Equivalent to resampling matched observations while conditioning on
    # the already-generated predictions. This ignores training-set dependence.
    rng = np.random.default_rng(20261222)
    total = len(data)
    counts = rng.multinomial(total, [regressed/total, 1-(improved+regressed)/total, improved/total], size=100_000)
    boot = 100 * (counts[:, 2] - counts[:, 0]) / total
    print(f"\n{label} -> Smoothed stack (unweighted)")
    print(f"Both correct: {both_correct}; both wrong: {both_wrong}; corrected: {improved}; regressed: {regressed}")
    print(f"Exact McNemar, two-sided (OOF diagnostic): p={p_mcnemar:.6f}")
    print(f"Matched-fold gain: {100*delta:.6f} pp; wins/ties/losses: {(folds.d>0).sum()}/{(folds.d==0).sum()}/{(folds.d<0).sum()}")
    print(f"Corrected t={corrected_t:.6f}, df={n-1}, approximate p={p_corrected:.6f}, 95% CI [{ci[0]:.6f}, {ci[1]:.6f}] pp")
    boot_ci = np.quantile(boot, [.025, .975])
    print(f"Descriptive paired bootstrap (100,000 resamples, seed 20261222): 95% percentile interval {boot_ci} pp")
    return dict(comparison=label, corrected=improved, regressed=regressed,
                both_correct=both_correct, both_wrong=both_wrong,
                gain_pp=100*delta, mcnemar_p=p_mcnemar, corrected_t_p=p_corrected,
                ci_low_pp=ci[0], ci_high_pp=ci[1],
                bootstrap_low_pp=boot_ci[0], bootstrap_high_pp=boot_ci[1],
                wins=int((folds.d>0).sum()), ties=int((folds.d==0).sum()),
                losses=int((folds.d<0).sum()))

if __name__ == "__main__":
    original = pd.read_csv(ROOT/"results/tables/predictions.csv").query("model == 'Stack'")
    stability = pd.read_csv(ROOT/"results/stability/predictions.csv")
    single = stability.query("model == 'Single stack (unweighted)'")
    smoothed = stability.query("model == 'Smoothed stack (unweighted)'")
    comparisons = [compare("Original stack", original, smoothed),
                   compare("Single stack (same candidate families)", single, smoothed)]
    pd.DataFrame(comparisons).to_csv(ROOT/"results/tables/followup_statistics.csv", index=False)
    print("\nExploratory only. The published article cannot be tested without matched predictions or matched reimplementation.")
