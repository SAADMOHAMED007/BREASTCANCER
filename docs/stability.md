# Smoothed stacking: exploratory accuracy extension

## Benchmark and result

Rahman et al. (2021), [Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/#table-7), report **98.70%** average ten-fold test accuracy. The 98.80% figure in Table 3 is the mean test accuracy across 30 runs, a different protocol.

The original study remains unchanged. On its same ten shuffled, stratified outer folds (seed 0), the smoothed stack and smoothed vote both produced **98.7688%** mean accuracy. The gain from the original stack (98.2425%) is **+0.5263 percentage points**; the numerical difference from the published ten-fold benchmark is **+0.0688 points**. The requested 98.71% target was met.

| Procedure | Mean CV accuracy | Correct | FP | FN |
|---|---:|---:|---:|---:|
| Original stack | 98.2425% | 559/569 | 4 | 6 |
| Expanded stack (follow-up) | 98.5934% | 561/569 | 2 | 6 |
| Smoothed stack (unweighted) | 98.7688% | 562/569 | 2 | 5 |
| Smoothed vote | 98.7688% | 562/569 | 1 | 6 |

The smoothed stack has 97.66% mean fold sensitivity, 99.44% specificity and 98.35% F1. The stack and vote tie in accuracy; the former misses one fewer malignant observation. Pooled accuracy is 562/569 = 98.7698%, slightly different from the unweighted mean of ten fold accuracies.

## Method

1. Keep all 569 records and the original 30 measured predictors; exclude ID and diagnosis from X. Malignant = 1.
2. Hold out the same outer fold used in the original evaluation. Split the remaining records into five stratified inner folds (seed 42).
3. For each of 29 preprocessing/model families, compare candidate settings using inner out-of-fold predictions: standardized, log, square-root, Yeo-Johnson, rank, mixed and relative morphology transformations; SVM, logistic regression, selected logistic regression, regularized QDA and ANN.
4. Rather than choosing only the single best candidate in each family, choose the three highest inner-accuracy candidates (stable index order for ties). Normalize their margins by their inner out-of-fold standard deviations. Average the three margins for each family. This reduces sensitivity to a single hyperparameter choice.
5. Train a regularized logistic regression meta-model (C=1) on the 29 resulting inner out-of-fold columns; refit each selected base estimator on the full outer training fold and generate the corresponding held-out columns. The unweighted stack uses the default decision threshold of zero. The alternative vote averages the 87 candidate decisions and uses the fixed 50% threshold.
6. Evaluate once on the outer fold. Repeat for ten folds and calculate the unweighted mean of fold accuracies, all confusion counts, and other metrics.

All feature transforms, feature selectors, hyperparameter choices and margin scales use outer training data only. No rows are deleted, no identifiers are used, and no outer labels are used for individual fold fitting. The inner predictions are reused for configuration selection and meta-model training: although each individual base prediction is out-of-fold, its selection depends on the inner labels. This may induce inner-selection optimism; a stricter cross-fitting design would repeat selection inside each meta-training split. Outer-fold isolation is preserved for a fixed procedure, but post-hoc selection among procedures on the same outer folds creates additional research-level selection bias.

## Reproduction

From the repository root:

    python src/extension.py
    python src/followup.py
    python src/stability.py
    python tests/check_extensions.py

The source for the final method is src/stability.py, which imports the candidate library and margin conversion from src/followup.py. These scripts use the same local data and split definitions as src/core.py. The executed results are in results/stability/comparison.csv, scores.csv, predictions.csv and choices.csv. The notebook notebooks/09_smoothed_stacking.ipynb displays the comparison and fold results. Original tables remain unchanged, and the original report is preserved as report/study_frozen.pdf. The updated manuscript integrates this extension; the current PDF includes an updated summary followed by the frozen pages.

## Limitations

This is a post-study exploratory extension after examining the existing WDBC results. Multiple procedures have been compared on the same dataset. While each outer fold is excluded from model fitting and parameter selection, the observed winning score can be optimistic due to the adaptive research process; it is not independent confirmation of superiority. The article does not specify identical folds, so the comparison is numerical, not a matched statistical test against the article. This is an academic benchmark, not a clinically validated diagnostic model. The 98.80% thirty-run test benchmark is not exceeded by this result.

## Statistical interpretation and confirmation

Run `python tests/statistical_comparison.py` to regenerate the paired diagnostics from the saved predictions. Original versus smoothed: 559 both correct, seven both wrong, three corrected and zero regressed. Exact two-sided McNemar p=0.250; approximate corrected paired t-test p=0.209 (95% interval -0.355 to +1.407 percentage points). The descriptive paired bootstrap interval is 0.000 to +1.230 points. The same-family single stack versus smoothed stack has a 0.175-point gain (McNemar p=1.000; corrected t p=0.509). These do not establish significant superiority and are conditioned on the selected experiments; the shared training sets also limit the usual independent-observation assumptions. No p-value against the article can be inferred from aggregate accuracy. Confirm with locked methods and an untouched independent cohort. See [derived statistics](../results/tables/followup_statistics.csv).
