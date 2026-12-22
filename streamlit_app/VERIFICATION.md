# Verification record · 18 December 2026

## Preservation and provenance

Before implementation the complete research tree was copied to the sibling directory WDBC-backup-20261218-042722. A byte comparison of all 187 original files found zero differences. No new files appeared outside streamlit_app in the research tree. No notebook, report or experimental script was regenerated. The study contains 15 PNG/PDF figure pairs. Pilot experiments were excluded.

The audit covered the executed overview, seven revised notebooks, archived notebook, Python research modules, dataset documentation, protocol and reproduction notes, report source, model inventory and exported tables. Ten fitted fold pipelines were present. All-data deployment was absent.

## Recorded findings

| Procedure | 30 simulation test mean | Outer test mean |
|---|---:|---:|
| Published ANN | 98.80% | 98.70% |
| Original Adam | 96.24% | 97.01% |
| Reconstructed SCG | 96.86% | 97.71% |
| Regularized ANN | 96.94% | — |
| Fixed ANN reference | — | 97.71% |
| Optimized ANN | — | 97.72% |
| Quadratic SVM | — | 98.06% |
| Stacking | — | 98.24% |

The published training and validation means are 98.50% and 98.30%. Tables published_3 and published_7 give single-decimal Average rows. Averaging their displayed individual test rows gives 98.8133% and 98.69%, consistent with that rounding. No requested reference value conflicted with the saved summaries.

The optimized ANN recorded TP 204, TN 352, FP 5 and FN 8, or 556/569. The stack recorded TP 206, TN 353, FP 4 and FN 6, or 559/569. Its mean fold sensitivity was 97.19%, specificity 98.88%, F1 97.64% and ROC-AUC 0.995425. For example, pooled sensitivity is 206/212 or 97.17%. Rates use unweighted fold means unless explicitly pooled. Repeated splits count appearances. Fixed ANN reference and tuned ANN each made 13 errors, with recorded times of 0.60 and 325.68 seconds including applicable selection time.

## Checks and limitations

- Passed original tests/check.py with bytecode writing disabled. Verified gradients, partitions, orthogonality, metric recomputation for 530 outer evaluations, 920 search entries, five scores per entry and all fold decisions.
- Passed four application tests covering dimensions, class encoding, metadata, aggregate metrics, all 569 ANN decisions and scores, model caching, development medians, batch scoring and invalid CSV inputs.
- Passed Windows Python 3.13 startup from both app and repository directories. Edge desktop navigation reached all nine pages. Browser interactions exercised optimized architecture, performance tabs, an incorrect retrospective example, hidden label and reveal, manual example, invalid CSV and two-row CSV. Downloads included procedure comparison, template, predictions, credits and PDF.
- An early browser run caught a deployment class-string conversion failure. It was corrected and the full interaction sequence passed after a server restart. Sidebar labels wrapped in the first screenshot. Adjusted padding, alignment and text contrast. Visually checked Home and optimized architecture at 1440 × 940.
- Deployment selection emitted SciPy's ignored iprint option warning and iteration-limit warnings among candidate fits. The selected final fit ran 40 iterations out of 350. The selected model has no independent test accuracy. Only SCG seed 100 has an exported epoch loss history.
- Untested conditions include a fresh Windows installation, physical projector, mobile device, network-disconnected machine and every possible chart configuration. Installation uses public packages. Optional reference links need internet. No patient use or clinical validation.

## Interface choices

This was a new dashboard. The visual direction follows the project's experiment records. Spacing uses a four-pixel grid and compact sidebar rows. Navy, white and teal separate headings from selections. Material line icons align with navigation labels. Copy distinguishes the training and testing protocols. Sentence-case headings and tabular numbers support projection. The overview pairs the fold matrix with a research question. Hover details identify row indices. Each mark encodes a saved decision. Motion is limited to control feedback. No image prompt or generated illustration was used.

Design workflow credit to [unslop by Damir Sokolovsky](https://heydamir.design/unslop), CC BY 4.0.

## Files created under streamlit_app

- app.py, ui.py, style.css and .streamlit/config.toml provide navigation, chart conventions and the theme.
- views/overview.py, views/study.py, views/evaluation.py and views/demo.py implement the nine views.
- research.py and prepare.py handle data access, scoring, explanation and explicit deployment training.
- artifacts/deployment.joblib and artifacts/metadata.json contain the fitted pipeline and reproducibility details.
- team.json, requirements.txt and run_app.bat support local use.
- tests/test_app.py and tests/browser.py cover data and browser regressions.
- README.md, GUIDE_FR.md, PRESENTATION_SCRIPT.md and VERIFICATION.md document operation and findings.

## Follow-up update · 22 December 2026

The post-study extension reached 98.77% on the same ten outer folds (562/569 correct). The original 53 model evaluations and 920 search entries were independently rechecked; all follow-up predictions were rechecked. Streamlit unit tests passed, and Streamlit AppTest exercised Home, Model Performance, Research Comparison and About with no exceptions. The new result was present in the first three views. The ANN demo remains unchanged. Full live browser rendering of the updated views was not retested. The integrated Markdown and HTML report were regenerated. Because native PDF printing was unavailable, the PDF contains a new selectable-text summary page followed by six unchanged historical pages, verified by text extraction.
