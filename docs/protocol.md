# Audit and analysis plan | fixed before model fitting

Original cells 2–7 already exclude ID, scale training only, stratify and restore minimum-loss weights. Retain these for verification. Replace anonymous columns and global warning suppression. Cells 9–15 calculate tests throughout exploration and use naive paired tests and intervals. Remove test access from search and use descriptive dispersion plus approximate overlap correction. Cell 20 pools stopping data into training. Separate them. Retain cell 22 estimators and separate Table 3 from Table 7 in cell 24.

1. Verify data and replay Adam with seeds 100–129 and shuffled stratified CV seed 0. Run two-output SCG approximation on random 70/15/15 and a separate 399/170 interpretation. Sweep 4 × 11 with seeds 0–9, validation only.
2. Use the same ten stratified outer folds (seed 0) for every comparison. Within each training pool use five stratified folds (seed 42) to maximize accuracy, break ties by candidate order. Fixed decision rules. Record malignant recall and specificity separately. Primary contrast is tuned ANN minus inherited Adam on matched folds. All other comparisons exploratory.
3. Budget per fold: L9 with four factors, controlled variants, up to 12 additional TPE trials, 2 sizes per feature method, up to 24 settings per conventional family, fixed small ensemble library with inner weight choice. Repeat a fixed standardized regularized ANN on the original thirty splits. No further search based on outer scores. No independent external cohort.

---

**Post-study amendment (exploratory, not part of the frozen plan):** after the original analysis the team evaluated additional families and smoothed stacking on the same outer folds. See [stability.md](stability.md) for the separate methodology, 98.77% result and limitations. The original no-further-search rule applies to the frozen study only.
