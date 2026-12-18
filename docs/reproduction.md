# Reproduction checklist and change log

[Rahman et al., PeerJ Computer Science 7:e344](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/) and [MATLAB supplement](https://doi.org/10.7717/peerj-cs.344/supp-1). The question is whether tuning hidden width makes WDBC classification accurate and robust. A high score at one width does not demonstrate robustness.

| Source | Published experiment | Inherited cells (zero based) | Corrected notebook and status |
|---|---|---|---|
| Dataset, Figs 1–4 | Generic network, illustrative four-input network, proposed single hidden layer with 15 units and two outputs, processing flow | 2–7 | 01, 02. Verified labels and input order. Reconstructed topology |
| Eq 1, Table 1 | Binary L21 with 20 columns and claimed L4 partition design | 11–12 | 03. L21 fails balance, L4 mapping unavailable. Verified replacement L9 |
| Table 2 | Width 10–20, four partitions | 9–12 | 02. Repeated factorial with train and validation only |
| Table 3 | Thirty simulations, 98.5 / 98.3 / 98.8 percent, 1.2 percent error | 14–15 | 02. All seeds, two split readings |
| Figs 5–7 | Cross-entropy, training state, 20 error bins | 17–18 | 02. Seed 100, gradient norm, retained checkpoint, one residual per case |
| Figs 8–11, Table 4 | Confusions and ROC curves | 17–18 | 02 and 07. True labels in rows, M positive |
| Table 5 | MATLAB Classification Learner, 20 alternatives, quadratic SVM 97.7%, coarse Gaussian 98.1%, boosted and RUSBoost 62.7% | 22,24 | 04. All 19 inherited estimators plus RUSBoost. MATLAB defaults and folds unknown |
| Table 6 | Seven published comparators from 92.98 to 98.24%, including PSO, SMO, GA-ANN, MA-SVM, APSO-NN, KNN and stacked classifiers | 24 | Report §3. Context only, heterogeneous studies |
| Table 7 | Ten folds, 98.5% training and 98.7% test | 20,24 | 02, 07. Matched stratified folds |

## What can be established

The prose refers to gradient descent. The supplementary script sets patternnet with trainscg, removeconstantrows and mapminmax, random sample division at 70/15/15 and crossentropy. The supplied script assumes input and target already exist. It computes overall label error on all inputs and masked losses by subset. It does not specify a 30-run driver, OA selection, fold generator, target ordering, filtering, initial weights or seeds. The paper counts ID and diagnosis among 32 fields and uses N in one description. The local records use B. We exclude both fields and use 30 measurements. No constant columns were observed. No unspecified denoising was attempted.

The main text calls the hidden function sigmoid. Its exact subtype is not set in the script. Use logistic and a separate tanh sensitivity check. Two logits give p(j)=exp(zj)/Σexp(zk). Minimize mean −log p(true class). The original Python binary sigmoid represents the same probability family via the logit difference, with a different parameterization and optimization path. Fig 5 indicates minimum 0.031613 at epoch 20, Fig 6 shows gradient 0.032875 and six checks at 26. The text also calls 26 best. Six failures is an inferred patience.

Python SCG estimates directional curvature by a gradient difference along the descent direction, damps negative curvature, compares actual with predicted decrease, then updates a conjugate direction. Glorot-style uniform draws, damping, accepted-step accounting and a 250-attempt cap are implementation choices. Analytic gradients are checked by centered differences. This is an approximation to MATLAB. Pilot CSVs retain the calculation that counted rejected steps against patience. They are excluded from all summaries. No seeds were dropped.

Direct splits use 397/86/86 after rounding. Separately, the text describes 399 development records with 279/60/60 internally and a 170-record external-to-development subset. SCG 399 leaves the internal 60 test cases unused. Figure 8 counts 247+146 correct among 399, Fig 10 counts 106+62 among 170. Table 4 calls these cross-validation results and reports test sensitivity 99.1%, specificity 98.4%, F-score 98.8%. With benign first, malignant recall from Fig 10 would be 62/63 and specificity 106/107. The printed sensitivity appears to use the other class. A raw 99.2% is unattainable on 86 or 170 observations rounded to one decimal. Similarly, 98.8% cannot be a single ordinary 57-case fold accuracy. The paper does not explain aggregation. No misconduct is inferred.

## Orthogonality

Equation 1 labels a binary matrix by run and column counts. A strength-two binary array needs equal counts of 00, 01, 10 and 11 per column pair. 21/4 is nonintegral. Table 1 resembles an identity matrix with a repeated row 19 at 21. Even marginal balance is impossible. The three percentages sum to 100 and the paper supplies no two-level coding for its four splits. Table 2 lists validation peaks at width 15 of 93.9, 96.2, 98.3 and 93.8 percent, including ties. No reproducible S/N calculation or response vector accompanies Table 1.

Our 44-cell factorial uses S/N = −10 log10(mean(1/a²)) with positive percentage accuracies a. A zero makes S/N minus infinity. The separate L9 uses all pairs i,j in {0,1,2} and columns i,j,i+j,i+2j modulo 3. Every pair occurs once. Factors are width, nonlinearity, L2 and scaling. Average S/N at each level, rank factors by within-fold range averaged over folds, combine maxima, confirm on inner folds and evaluate on the outer fold. Four main effects consume all eight degrees of freedom. Interactions may be aliased. Confirmation on reused inner folds is descriptive.

## Changes to inherited functions

- train_ann retains the original two shuffles, batch 32, learning rate .005, 500 epoch cap, patience 10, tolerance 1e−6 and deep copy for exact replay. The separate Stopped estimator splits before scaling and supports tuning. L-BFGS uses full training data and its own convergence rule. The SGD comparison uses sklearn defaults and a 500-iteration cap. Optimizer comparisons also differ in stopping and batch policy.
- split_3way returns disjoint row indices. Stratification is explicit. one_run isolates validation-only sweeps. Historical tests across 18 widths and unadjusted paired t tests were retired. one_fold separates the stopping subset from training accuracy.
- metrics fixes the label order and computes rates on [0,1]. Precision with zero positive predictions is defined as zero. Binary scores use >0.5, classifiers use native decisions, SVM AUC uses margins and hard voting uses vote fractions. AUC is averaged within folds. Pooled ROC plots are illustrative because margin scales may differ.
- Original estimator definitions were extracted into legacy.py. Scaling, feature fitting and model selection are local to the training portion. The frozen stack uses calibrated SVM, LR, ANN and Extra Trees with out-of-fold probabilities. Voting searches triples or weights within inner validation. Dropout and ANN cost weights were omitted to constrain complexity without an agreed cost ratio.
- Parallel jobs use one numerical thread per worker. Completed CSV groups and fold markers replace long per-call cache paths on Windows. Timing includes selection for tuned procedures, excludes interpretation and is affected by parallel load. Shared searches mean times should never be summed across models as wall time.

