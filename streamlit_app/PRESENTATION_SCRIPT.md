# Presentation notes

Before class, fill team.json, open the application, and keep report/study.pdf and results/figures open in a second window. Use the light theme. The headings below give the recommended page order and actions. Pause while each chart updates.

## Two minutes

**0:00–0:25 · Home. Point at the two accuracies.**

“Could we reproduce published results for breast cancer classification by tuning an artificial neural network? We used 569 Wisconsin records. Each mark represents one held-out decision. Our optimized neural procedure averaged 97.72 percent across ten folds. Our final smoothed stack reached 98.77 percent, compared with 98.24 percent for the original stack.”

**0:25–0:50 · ANN Architecture. Switch Adam to SCG.**

“Thirty measurements describe cell nuclei. Our original implementation has fifteen hidden units and a single sigmoid output. Our scaled conjugate gradient reconstruction uses two softmax outputs. The training algorithm and stopping conditions also change, so we cannot attribute every difference to one factor.”

**0:50–1:10 · Taguchi Optimization. Scroll to L9.**

“A balanced binary pair requires equal counts for four combinations. Twenty-one runs cannot provide that balance. We tested an alternative nine-run array with four three-level factors and checked the proposed settings inside each training fold.”

**1:10–1:40 · Prediction Center. Click Misclassified, Predict and Reveal Actual Diagnosis.**

“I deliberately selected a failure. This decision was stored when the observation was held out. The score describes the network output. Now we can compare the prediction with the recorded label. This is a retrospective demonstration for teaching.”

**1:40–2:00 · Research Comparison. Show the cost paragraph.**

“The fixed regularized network made the same thirteen errors in total as the tuned procedure at much lower cost. Our exploratory smoothed stack then reached 98.77 percent, numerically above the article's 98.70 percent cross-validation benchmark, with seven rather than ten errors. The separate 98.80 percent repeated-test target remains unreproduced.”

## Five minutes

**0:00–0:35 · Home. Trace the ten rows.**

“Our research asks whether tuning hidden width can recover the accuracies reported by Rahman and colleagues. The article reports two different experiments. One averages thirty simulations. The other averages ten cross-validation folds. We kept those comparisons separate. On this screen, each mark represents one held-out observation for the smoothed stack. The red marks are missed malignant examples and the amber marks are false alarms.”

**0:35–1:05 · Dataset Exploration. Choose a feature and open Scatterplot.**

“The Wisconsin dataset has 357 benign and 212 malignant observations. Ten characteristics of cell nuclei each contribute a mean, a standard error and a worst value. That gives thirty numerical inputs. We exclude identifiers and encode malignant as one. Some measures, such as radius and perimeter, carry related information. That matters later when interpreting feature importance.”

**1:05–1:45 · ANN Architecture. Switch from SCG to optimized folds 0 and 6.**

“The reconstruction has one layer of fifteen logistic units and two softmax outputs. Each unit combines weighted inputs and a bias. Backpropagation computes derivatives of cross-entropy, and scaled conjugate gradient uses those derivatives to choose updates. The recorded loss curve comes from one SCG run. We retained the checkpoint with the lowest validation loss. Now look at the optimized network. Different training sets led to different choices. These two folds even differ in depth.”

**1:45–2:25 · Taguchi Optimization. Show validation and S/N, then the L9 table.**

“We tested eleven widths and four partitions in a full factorial sweep. The original binary L21 could not balance the four combinations of any pair of binary columns. We therefore verified a separate L9 array. We varied width, activation, L2 strength and scaling. The larger-is-better statistic penalizes low validation scores. We combined the strongest levels, performed a confirmation run and compared additional candidates. Five inner folds guided selection while the outer test rows stayed separate.”

**2:25–3:05 · Model Performance. Show Tuned ANN, then select Ensemble and Stack.**

“The optimized ANN classified 556 observations correctly. It missed eight malignant observations and flagged five benign observations. The stack combined logistic regression, a calibrated quadratic SVM, a neural network and extra trees. It missed six malignant cases and flagged four benign cases. Our headline rates average fold metrics. The confusion matrix instead adds counts. These calculations can differ because one fold is smaller. The stack led an exploratory comparison of 53 procedures.”

**3:05–3:50 · Prediction Center. Use Random and reveal, then repeat with Misclassified.**

“Before the reveal, we see only the model decision and score. The saved model for this fold did not train on this observation. Now we reveal the stored diagnosis and check agreement. Let’s deliberately examine a failure too. For new numerical inputs, we use a separately fitted ANN with robust scaling and twenty hidden units. We have no independent accuracy estimate for that full-data fit. These outputs have no validated medical interpretation.”

**3:50–4:20 · Explainable AI. Choose Tuned ANN and enter the earlier row.**

“Global importance asks how accuracy changes when we shuffle a measurement. The individual chart asks a different question. How would this row’s score change if one value were replaced by its development median? Each bar represents one such comparison. Related features may compensate for one another. These bars cannot establish a medical cause.”

**4:20–5:00 · Research Comparison, then About the Project. Show report download.**

“Across matched folds, Adam averaged 97.01 percent and the optimized ANN averaged 97.72 percent. The approximate interval for the gain includes zero. The fixed regularized ANN made thirteen errors too and took substantially less computation. Stacking remained roughly 0.46 percentage points below the article’s ten-fold result. Differences in randomization, software and validation could contribute. Our next step would be independent validation. The report documents the full protocol and its limitations.”

## Backup plan

If a page stalls, open the PDF and use figures architecture.png, effects.png and outer.png in results/figures. For a failed live prediction, open results/tables/errors.csv, filter model to Tuned ANN, cover target and type, then reveal them after reading prediction. State that this is a saved error. For a malformed CSV use the downloaded template. Do not retrain during class.

## Twenty likely questions

1. **Why WDBC?** It is the numerical benchmark used by the reference study.
2. **What is the positive class?** Malignant, encoded as one.
3. **What does worst mean?** The mean of the three largest measurements for each descriptor.
4. **Why remove ID?** It identifies records and has no role in the measurement vector.
5. **How did you avoid leakage?** Fit preprocessing and selection inside training partitions and reserve outer rows for evaluation.
6. **How many parameters does Adam have?** 31 × 15 + 16 = 481 including biases.
7. **Why does SCG have 497?** Its output layer has two sets of sixteen parameters.
8. **Why cross-entropy?** It penalizes low probability assigned to the true class, particularly confident errors.
9. **How does early stopping work?** Save the lowest validation loss and restore that checkpoint after patience runs out.
10. **Why question L21?** Equal frequencies for four binary pairs require a multiple of four runs.
11. **What does L9 sacrifice?** Main effects use all eight degrees of freedom. Interactions can be aliased.
12. **What does S/N reward?** High validation accuracy with fewer low scores under the reciprocal-square criterion.
13. **Why nested validation?** The outer fold tests the entire selection procedure on unseen rows.
14. **Are 920 candidates all ANNs?** No. Search records span several families and folds, including repeated configurations.
15. **Why do pooled and mean metrics differ?** Pooled counts weight cases equally. Fold means weight folds equally. Ratios also need not average linearly.
16. **Is the gain established?** The approximate paired interval spans about −1.07 to +2.48 percentage points. Evidence is inconclusive.
17. **Is stacking an ANN?** It combines predictions from four estimators with a logistic meta-model.
18. **Why use a separate deployment fit?** Each saved model omits an outer fold. The new pipeline uses all development rows after internal selection.
19. **Why use feature replacement?** It is fast, reproducible and tied to the fitted model. Correlations limit interpretation.
20. **Could this be used clinically?** No clinical validation was performed. External evaluation, calibration and clinical review would be required.

## Final improvement (30-second explanation)

“We retained the top three settings per model family from the inner validation folds, instead of selecting one. We normalized and averaged their decision margins, then trained a logistic regression meta-model on the resulting family scores. We kept the ten outer folds unchanged. Accuracy rose from 98.24 to 98.77 percent, with seven instead of ten errors. This exceeds the article's 98.70 percent numerically, but remains exploratory because the article's folds are unknown.”
