# Exploratory accuracy follow-up (intermediate experiments)

**Update:** This document describes the intermediate 98.59% experiments. The subsequent [smoothed stacking extension](stability.md) reached 98.77% and met the target.

## Objective and result

The original frozen study's best matched ten-fold accuracy is 98.2424812% (559 correct decisions, 10 errors). The new target was at least 98.71%, slightly above the published mean of 98.70% (transcribed in results/tables/published_7.csv).

The first three follow-up experiments' highest mean accuracy was **98.5933584%**, i.e. an improvement of **0.3508772 percentage points**. This corresponds to 561 correct decisions and eight errors, or 98.594% when pooling predictions. At this intermediate stage the target was not achieved: seven errors or fewer would exceed it on these folds. The remaining shortfall was about 0.117 percentage points. A subsequent smoothed-stacking approach reached **98.7688%** (+0.5263 percentage points), meeting the target. See [final methodology and result](stability.md).

## Methods

1. `src/followup.py`: seven representations (standard, logarithmic, square root, power transform, empirical rank transform, mixed transforms, relative morphology) with logistic regression, selected logistic regression, SVM, regularized QDA and ANN. The expanded logistic stack trains on inner out-of-fold standardized decision margins from 29 selected families.
2. `src/followup_ensemble.py`: adds original classifier families and complementary tree models, plus SVMs with selected inputs. It tests logistic or SVM meta-models and small threshold changes chosen from inner meta-validation.
3. `src/followup_regularized.py`: adds quadratic feature interactions, shrinkage via ridge regression and regularized logistic regression, partial PCA whitening, and neural-network probability averaging across five fixed seeds.
4. `src/followup_consensus.py`: equal hard vote of the three fixed C=1 logistic stacks. No weight or decision rule is chosen using the outer labels.

## Comparison (matched folds)

| Model | Mean CV accuracy | Correct | FP | FN |
|---|---:|---:|---:|---:|
| Original stack | 98.24% | 559 | 4 | 6 |
| Expanded stack C=1 | 98.59% | 561 | 2 | 6 |
| Vote ensemble, all 29 families | 98.59% | 561 | 1 | 7 |
| Diverse stack C=1, fixed threshold | 98.59% | 561 | 2 | 6 |
| Regularized stack C=1 | 98.59% | 561 | 3 | 5 |
| Consensus of three C=1 stacks | 98.59% | 561 | 2 | 6 |

The regularized stack makes one fewer malignant false-negative error than the original stack, but still makes five. A difference of two correct predictions does not establish statistical or clinical superiority. Accuracy alone is insufficient for clinical decision-making.

## Validation and reproducibility

Each experiment uses the same shuffled stratified outer folds (seed 0) on all 569 records, and five inner folds (seed 42) for candidate choice. No ID is included as a feature. All learned transformations and selectors are fitted inside training pipelines. For the stacking procedures, the inner predictions used to select a family are reused to fit its meta-model. These inner predictions can therefore be optimistic; the outer assessment remains separate. All outer scores, including weaker models, are kept.

These experiments explicitly extend the frozen study after its results were known. The highest of many exploratory scores can be optimistic; they are not a confirmatory result on an independent cohort, nor proof of outperforming the article's different protocol. No patient outcome was excluded, folds changed, or metric fabricated. No clinical use is intended.

Run, in order:

```powershell
python src/extension.py
python src/followup.py
python src/followup_ensemble.py
python src/followup_regularized.py
python src/followup_consensus.py
python tests/check_followup.py
python src/stability.py
python tests/check_extensions.py
python src/followup_notebooks.py
python src/stability_notebook.py
```

Each result directory includes individual outer scores, row-level predictions, and a summary. Search tables are retained for all three fitting experiments. `tests/check_followup.py` recomputes every outer metric, checks that each row is predicted once per procedure on the correct fold, and verifies the gain against the original stack. The original report, protocol, archive and all original result tables are preserved.
