# Can hidden-layer tuning reproduce 98.8% on WDBC?

**Reconstruction, validation and error analysis**
Business Analytics · Machine learning research project

## 1. Abstract

We reconstructed a 15-unit classifier for the Wisconsin Diagnostic Breast Cancer dataset and evaluated whether tuning its hidden layer improved generalization. Thirty random splits gave **96.86%** mean accuracy for a Python scaled conjugate gradient (SCG) reconstruction. The inherited Adam implementation reproduced its recorded 96.24%. On matched ten-fold evaluation the tuned neural network achieved **97.72%**. Its estimated gain over Adam was 0.71 percentage points, with an approximate 95% interval from −1.07 to +2.48 points. The original fixed stack achieved **98.24%**. An exploratory follow-up using smoothed stacking achieved **98.77%** (562/569 correct), a gain of 0.5263 percentage points on the same outer folds. This numerically exceeds the article's 98.70% ten-fold mean, but the protocols are not identical and statistical superiority has not been established. The separate 98.80% repeated-test result has not been reproduced.

## 2. Introduction

A diagnostic classification benchmark asks how well a rule learned on labeled examples transfers to other examples. With 569 observations, a single error changes an 86-case test result by 1.16 percentage points. A perfect split can coexist with a modest mean. We therefore report the entire distribution and count missed malignant cases.

## 3. Literature review

The dataset documentation links the ten nuclear descriptors to the image-analysis work of Street, Wolberg and Mangasarian [1]. Rahman et al. [2] compare neural networks with margin classifiers, trees, neighbors and earlier studies. Their Table 6 spans 92.98–98.24% before the proposed model. Using a common dataset alone does not ensure identical training information or validation. Møller’s SCG method [3] uses gradient information and adaptive curvature correction. Nadeau and Bengio [4] explain why reusing examples complicates variance estimation.

## 4. Problem statement

Can we recover the reported 98.8% average test accuracy and 98.7% mean ten-fold accuracy? Does inner selection improve a neural classifier relative to the inherited Adam procedure while retaining malignant recall? Our primary comparison was fixed before optimization. The highest score among all candidate families is exploratory.

## 5. Dataset description

The original file contains 357 benign and 212 malignant records. All 30 predictors are finite, nonnegative numeric measurements. Checks found zero missing entries, duplicate rows, duplicate feature vectors or repeated identifiers. We excluded ID and encoded M as one. Each image provides mean, standard error and worst (average of the largest three) values for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension.

![Size and contour overlap between labels](../results/figures/overview.png)

Mean radius has 14 observations outside the conventional interquartile fences. We kept them. Variance inflation factors above 3,700 for mean radius and perimeter indicate severe linear redundancy. These whole-file summaries describe the benchmark and never determine fitted selectors.

## 6. Original article methodology

The supplemental MATLAB script [2] sets one 15-unit hidden layer, SCG, random 70/15/15 division, constant removal, range mapping and cross-entropy. The paper specifies a sigmoid hidden function and softmax outputs. Its width study covers 10–20 at 50/25/25, 60/20/20, 70/15/15 and 80/10/10. Published training and validation means are 98.5% and 98.3%. An additional 399/170 division appears in the text and confusion matrices. The supplement does not reconstruct every simulation.

The proposed binary L21 cannot provide equal pair frequencies because 21 is indivisible by four. The mapping between columns and width is also unclear. We distinguish the published claims from independently testable designs in the reproduction checklist [5].

## 7. Reproduction methodology

We fit MinMax to [−1,1] on training rows, apply a logistic hidden layer and minimize average negative log probability of the true class. SCG uses finite differences of analytic gradients along search directions. We retain the minimum validation loss and stop after six accepted updates without improvement. A pilot showed that counting rejected optimizer proposals could halt learning before weights changed. We corrected this behavior for every seed and retained the pilot files. No pilot metric enters the final tables.

![Seed 100 loss, gradient and residuals](../results/figures/learning.png)

Thirty seeds 100–129 generate both random direct splits and a sensitivity analysis with 279 optimization, 60 validation, 60 unused internal test and 170 evaluation cases. A separate Adam replay keeps stratification and the original best-weight restoration. Ten shuffled stratified folds use seed 0. Within each development fold the reconstructed networks reserve 15% for stopping.

## 8. Proposed improvements

We first fixed an economical model with standardized inputs, 15 logistic units, L-BFGS and L2 coefficient 0.1. Controlled ablations separately changed the scale, penalty, nonlinearity, depth or feature count. A second strategy selected the network within training data. A strength-two L9 crossed three levels each of width, activation, penalty and scale. We averaged the larger-is-better statistic −10 log10(mean(1/a²)) across rows sharing a level, with a measured in percentage units across inner folds. The predicted settings were checked together. We also tested 12 Optuna TPE trials per outer fold.

![Validation signal-to-noise main effects](../results/figures/effects.png)

## 9. Experimental design

Protocol A estimates fixed procedures and describes the 440 validation-only SCG fits. Protocol B uses identical outer folds for 53 procedures. Tunable procedures use five inner stratified folds with seed 42. Fixed baselines need no inner selection. Grid and randomized searches include logistic regularization, SVM kernels and tree parameters. Correlation filtering, mutual information, ANOVA, RFE, L1 ranking and PCA compete at 10 or 20 dimensions using a common logistic estimator. The stack trains a logistic meta-model on inner out-of-fold probabilities from logistic regression, a calibrated quadratic SVM, the fixed ANN and Extra Trees. Voting triples and probability weights are selected by inner accuracy. No test-dependent threshold was chosen.

Accuracy is (TP+TN)/N. Sensitivity and specificity are TP/(TP+FN) and TN/(TN+FP). Balanced accuracy averages them. Precision is TP/(TP+FP), F1 is 2TP/(2TP+FP+FN), and ROC-AUC measures score ranking. Metrics are unweighted fold means with sample SD. Confusions are summed. Repeated test counts represent appearances.

For paired differences d we report mean(d) ± t(0.975,n−1) × SD(d) × √(1/n + test/development), with ratio 1/9 for ten folds. We apply the same inflation heuristically to score intervals [4]. These are sensitivity estimates under a simplified dependence assumption. They do not guarantee nominal coverage. All model families share one cohort.

## 10. Results

| Procedure | Design | Accuracy ± SD (%) | Recall (%) | Specificity (%) | F1 (%) | AUC | FN / FP |
|---|---|---:|---:|---:|---:|---:|---:|
| Adam | 30 splits | 96.24 ± 2.30 | 93.75 | 97.72 | 94.89 | 0.993 | 60 / 37 |
| SCG | 30 splits | 96.86 ± 1.70 | 94.77 | 98.12 | 95.76 | 0.994 | 51 / 30 |
| Regularized | 30 splits | 96.94 ± 1.74 | 94.69 | 98.27 | 95.81 | 0.994 | 51 / 28 |
| SCG | Fixed CV | 97.71 ± 1.86 | 96.26 | 98.60 | 96.93 | 0.995 | 8 / 5 |
| Taguchi ANN | Nested | 97.54 ± 1.88 | 95.32 | 98.87 | 96.65 | 0.996 | 10 / 4 |
| Tuned ANN | Nested | 97.72 ± 1.44 | 96.26 | 98.60 | 96.93 | 0.995 | 8 / 5 |
| Quadratic SVM | Fixed CV | 98.06 ± 1.30 | 95.30 | 99.72 | 97.33 | 0.997 | 10 / 1 |
| ANOVA + LR | Nested | 98.07 ± 1.54 | 95.78 | 99.44 | 97.35 | 0.996 | 9 / 2 |
| Stack | OOF stacking | 98.24 ± 0.83 | 97.19 | 98.88 | 97.64 | 0.995 | 6 / 4 |

![Confusion counts and illustrative pooled ROC](../results/figures/outer.png)

SCG averaged 97.72% training and 97.64% validation. The 399/170 reading gave 97.20% test accuracy and the tanh variant 96.67%. The inherited Adam replay recovered 98.08% training, 97.25% validation and six target-reaching runs. Its CV mean was 97.01%. Separate default SGD and L-BFGS trials reached 69.19% and 95.81% on the repeated splits. SGD missed 795 malignant appearances. These training policies differ in more than the optimizer.

## 11. Comparative analysis

The factorial validation maximum of 97.79% included widths 10, 13 and 14 at 70/15/15. The L9 ranked L2 first by mean range (0.105 dB), followed by width, scale and activation. It selected alpha 1 in every fold. Width 15 was selected four times and 20 five times. This design offers little support for a unique width.

![Matched neural ablations](../results/figures/ablation.png)

The fixed reference achieved 97.71%, compared with 96.13% with weak regularization, 97.01% with tanh, 97.54% with two layers, 96.84% with 15 selected features and 97.36% with range scaling. Tuning and the reference both made 13 errors. Their tiny mean difference reflects fold sizes. The tuned network beat Adam in five folds and tied in three. Its approximate interval includes no gain. Summed fold time was about 326 seconds for tuning versus 0.60 seconds for the fixed reference on this machine, excluding interpretation.

Soft and weighted voting reached 97.89%, hard voting 97.71%. Stacking reduced the number of errors by one relative to ANOVA plus logistic regression. Even its exploratory difference against Adam has an interval spanning zero (−0.71 to +3.18 points). Selecting a winner among 53 procedures adds optimism.

## 12. Discussion

Permuting worst texture lowered held-out stack accuracy by 2.46 points on average. Worst radius and radius standard error each contributed about 1.32 points by this measure. Worst texture also led the tuned ANN and had the largest mean positive standardized coefficient in tuned logistic regression. CatBoost mean absolute SHAP values emphasized worst concave points, concavity and perimeter. Texture describes grayscale variation and contour measures capture shape. Correlated predictors can substitute for one another, so these rankings are model-specific.

Nine of ten stack errors also occurred in the tuned ANN. All six stack false negatives were shared. Stack decision scores for missed malignant cases ranged from about −4.28 to −0.59. All four false positives lay between 0.31 and 0.78. The missed cases include confident errors. The scores are logistic decision margins. No threshold was adjusted after examining them.

## 12.1. Exploratory follow-up: smoothed stacking

The original results above are retained as historical reference. The follow-up evaluates seven feature representations and 29 preprocessing/model families. Within each outer training partition, five-fold inner validation selects the three best hyperparameter settings in each family. Their decision margins are normalized using inner out-of-fold scores and averaged. A logistic regression meta-model (C=1) combines the 29 family scores. Selected base models are refitted on outer training data; the outer held-out cases are used only for evaluation. All 569 records and the original ten outer folds are preserved.

| Procedure | Mean CV accuracy | Correct | FP | FN |
|---|---:|---:|---:|---:|
| Original stack | 98.24% | 559/569 | 4 | 6 |
| Expanded stack | 98.59% | 561/569 | 2 | 6 |
| Smoothed vote | 98.77% | 562/569 | 1 | 6 |
| Smoothed stack (unweighted) | **98.77%** | **562/569** | 2 | 5 |

The paired out-of-fold decisions show three corrected cases and no regressions relative to the original stack (559 both correct, seven both incorrect). An exact two-sided McNemar diagnostic gives p=0.250; the approximate corrected paired t-test gives p=0.209 and a 95% interval of -0.355 to +1.407 percentage points. The descriptive paired bootstrap interval is 0.000 to +1.230 points (100,000 resamples). Compared with the single stack using the same families, smoothing improves accuracy by 0.175 points (McNemar p=1.000; corrected t p=0.509). These diagnostics do not establish statistical superiority. Out-of-fold predictions have overlapping training sets and the winner was selected after exploring 114 additional procedures on WDBC.

The observed 0.069-point advantage over Table 7 (98.70%) is numerical only; the article's fold assignments and paired predictions are unavailable. Table 3 reports a different repeated-test protocol (98.80%). A locked model and previously untouched external cohort, with prespecified metrics and paired comparison, are needed for confirmatory assessment. See [follow-up methodology](../docs/stability.md), [statistical script](../tests/statistical_comparison.py), [paired diagnostics](../results/tables/followup_statistics.csv), and [notebook 09](../notebooks/09_smoothed_stacking.ipynb).

## 13. Limitations

The exact MATLAB weights, data masks, preprocessing scope, factor coding and aggregation remain unknown. A single fixed split size cannot account for every printed percentage. Some L-BFGS candidates reached their iteration cap and were retained. No external cohort was available. The team had already examined WDBC. New splits cannot undo that exposure. This study estimates benchmark performance only and has no clinical validation.

## 14. Conclusion

The 98.80% repeated-test target remains unreproduced. The exploratory 98.77% cross-validation mean is numerically above the article's 98.70% mean, without proof of statistical superiority or clinical generalization. A small regularized neural model matched the tuned neural strategy in total errors at far lower cost. Independent evaluation of locked procedures on another cohort is required to confirm transfer and comparative performance.

## 15. References

1. Street WN, Wolberg WH, Mangasarian OL. Nuclear feature extraction for breast tumor diagnosis. SPIE 1905, 1993. See [WDBC documentation](../data/wdbc.names).
2. Rahman MA et al. Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer. [PeerJ Computer Science 7:e344](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/), 2021. [Supplement](https://doi.org/10.7717/peerj-cs.344/supp-1).
3. Møller MF. [A scaled conjugate gradient algorithm for fast supervised learning](https://www.sciencedirect.com/science/article/pii/S0893608005800565). Neural Networks 6, 525–533, 1993.
4. Nadeau C, Bengio Y. [Inference for the Generalization Error](https://jjcurtin.quarto.pub/iaml_l11/pdfs/nadeauC2003.pdf). Machine Learning 52, 239–281, 2003.
5. Project [reproduction checklist](../docs/reproduction.md), [protocol](../docs/protocol.md) and [complete results](../results/tables/comparison.csv).
