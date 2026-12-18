# WDBC | Neural network reproduction study

[Scientific report](report/study.pdf) · [Executed overview](main.ipynb) · [All results](results/tables/comparison.csv) · [Audit and change log](docs/reproduction.md) · [Team guide](docs/equipe.md) · [36 defense questions](docs/soutenance.md)

This project extends the supplied French notebook. The byte-identical [archive](notebooks/original_notebook.ipynb) retains the historical code and outputs for audit. **Run the revised notebooks only.** The archive expects a former working directory, reads test scores during exploration and uses superseded statistical comparisons.

## Findings

| Procedure | Evaluation | Mean accuracy | SD in points |
|---|---|---:|---:|
| Inherited Adam | 30 stratified splits | 96.24% | 2.30 |
| Python SCG | 30 random splits | 96.86% | 1.70 |
| Standardized L2 ANN | 30 stratified splits | 96.94% | 1.74 |
| Adam | 10 folds | 97.01% | 2.05 |
| SCG | 10 folds | 97.71% | 1.86 |
| Tuned ANN | 10 × 5 nested | 97.72% | 1.44 |
| Quadratic SVM | 10 matched folds | 98.06% | 1.30 |
| Stack | 10 folds with inner predictions | 98.24% | 0.83 |

Neither [published](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/) target was met. Tuning and the fixed L2 neural reference both made 13 outer errors. The stack missed six malignant cases and flagged four benign cases incorrectly. Model rankings are exploratory. See the [frozen plan](docs/protocol.md) and [paired intervals](results/tables/paired.csv). WDBC has been explored before. There is no independent clinical validation.

## Reproduce on Windows

Use Python 3.13, tested with 3.13.17 on Windows. Open PowerShell in this directory. The original workstation already has an environment at ../.venv. For a portable installation use a fresh environment.

~~~powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py tests/check.py
& $py src/run.py
~~~

The tests read trusted local joblib models. Only load project files from a trusted source. The run script resumes complete groups and folds, aggregates the tables and rebuilds figures. Default worker count is four. Set $env:JOBS="2" on a small laptop. Dependencies include compiled libraries and some downloads are large. In VS Code select the same environment as the notebook kernel. To register it in a separate Jupyter installation use the following command.

~~~powershell
& $py -m ipykernel install --user --name wdbc --display-name "Python WDBC"
~~~

### Fresh full run

~~~powershell
$env:WDBC_OUTPUT="replication"
& $py src/run.py
& $py tests/check.py
Remove-Item Env:WDBC_OUTPUT
~~~

A new output directory avoids mixing runs. Choose a new name whenever code, dependencies, data or settings change. The cache uses file presence and does not detect such changes. Keep the original results folder for article reference tables. Static report prose describes the delivered full run only.

### Fast smoke test

~~~powershell
$env:MODE="fast"
& $py src/run.py
& $py tests/check.py
Remove-Item Env:MODE
~~~

Fast mode writes preview/ and uses three outer folds, two inner folds, three repetitions, one sweep seed, two TPE trials and shorter randomized searches. Do not cite preview scores. Use a separate output name if WDBC_OUTPUT is set. Restart a live kernel after changing environment variables.

### Notebook and Colab use

Open main.ipynb at the project root or any of the seven numbered notebooks in notebooks/. Each reads the executed tables and starts the pipeline if missing. The main rebuild switch reruns the cache-aware script. The source of truth for the revised notebooks is src/notebooks.py. Running it regenerates and executes all eight, overwriting manual edits in the revised copies. Save changes first. It leaves the archive alone.

On Linux use python instead of the PowerShell variable. For Colab upload the entire extracted tree, change directory with %cd to the project root and use %pip install -r requirements.txt in a compatible runtime. Restart the runtime after installation. Run !python src/run.py from there. Python versions, binary wheel support and preinstalled packages may differ. Colab was not tested. The local environment is the reference.

## Read the experiment trail

- data/ contains the exact supplied WDBC files. SHA-256 of wdbc.data is D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A.
- src/core.py and replay.py implement fixed runs, the retained training loop, SCG and the common metrics. legacy.py preserves the 19 baseline definitions. design.py implements L9, selectors and neural variants. nested.py fits models and records scores. outputs.py and explain.py create charts, paired summaries and explanations.
- results/tables/published_1 through published_7 are reference transcriptions from [Rahman et al.](https://doi.org/10.7717/peerj-cs.344), CC BY 4.0, with simplified headers and expanded split labels. Published percentages use 0–100. Table 1 preserves a blank in row 13. Model-generated rates use 0–1 throughout. S/N uses percent units.
- runs.csv, cv.csv and sweep.csv retain individual fits. Use factorial.csv for grouped responses. Pilot files in results/experiments document the corrected SCG stopping issue and are excluded from analysis. Rejected pilot attempts are never needed to resume.
- scores.csv stores 530 outer evaluations. predictions.csv has one prediction per row per procedure. score can be a probability, decision margin or vote fraction. Use prediction for decisions. search.csv logs 920 candidates with five inner scores each, parameters and durations. Omitted parameters inherit the constructors in design.py and nested.py. Fold numbers and data row indices start at zero.
- comparison.csv contains means, descriptive SD, approximate accuracy bounds, total counts and elapsed seconds. Blanks indicate unavailable comparisons. Differences use matched Adam evaluations only. The article column is contextual. Never subtract scores across incompatible protocols. A repeats includes multiple appearances of each record. A folds and B folds each evaluate every record once per procedure.
- importance_mean.csv, stack_importance.csv and errors.csv support explanation. The figures directory includes PNG and vector PDF pairs. The report is available as PDF, Markdown and local HTML. src/print_report.py refreshes the manuscript table and HTML from the full results. Print HTML on A4 for the PDF.
- The original authors’ supplemental MATLAB script specifies SCG. The Python implementation uses a separate optimizer implementation and cannot guarantee MATLAB equivalence. During execution SciPy ignored sklearn's obsolete iprint verbosity option. Some L-BFGS candidates hit the iteration limit. Their scores are retained. No clinical use is intended.

