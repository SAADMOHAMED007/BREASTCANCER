# NeuroBreast AI

Local presentation companion for the Esprit WDBC study. Keep this directory beside data, report, results and src. The included model is ready to use. Only use trusted project artifacts. Joblib can execute code.

## Windows 11 setup

Open PowerShell in the research root with Python 3.13 installed.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
~~~

If script execution is disabled, use .\.venv\Scripts\python.exe directly in place of python. In VS Code select that interpreter. After installation, double-click streamlit_app\run_app.bat for the recommended light theme and loopback-only server. The root command uses Streamlit's working-directory settings. Choose Light in the browser if necessary. Stop with Ctrl+C. Internet is needed for installation and external reference links only.

Edit team.json for persistent credits. About also supports session edits and downloads a replacement file. Use the header from Prediction Center's template exactly, UTF-8 with comma separators. The example is WDBC row zero. Use only educational measurements and exclude identifying information. Uploaded CSV data stays in the local app session.

## Provenance

* research.py imports the original feature order, partitions and estimator factory. Keep MODE and WDBC_OUTPUT unset. IDs and diagnosis never enter the estimator. M maps to 1 and B to 0.
* Demo sample retrieves the saved Tuned ANN decision and score from predictions.csv. Each explanation uses the corresponding fold pipeline. The ten historical estimators are audit artifacts.
* Manual and CSV inference use artifacts/deployment.joblib, a separate scikit-learn preprocessing and classifier pipeline. To intentionally rebuild only those app artifacts, stop the server and run **python -B streamlit_app/prepare.py** from the root. Restart after rebuilding.
* Deployment uses design.ann with L-BFGS and five shuffled stratified development folds (42). Within each split, fit scaling on training rows. Evaluate the verified L9, its maximum mean S/N level combination and the fixed reference, then take the highest mean validation accuracy in candidate order. This bounded search omits TPE. Refit on 569 rows with network seed 0, 350 iteration limit and one numerical thread. Metadata records the schema, all scores and selected parameters. There is no separate deployment test set.
* Local explanation subtracts the score after replacing one measurement by its development median from the unchanged score. This is a sensitivity check, without an additive or causal interpretation. For stopped networks the development pool includes stopping rows. Global charts read the study's outer-fold permutation results.
* Test metrics are stored fractions. Article tables use percentages. Consult VERIFICATION.md for checks, warnings and the file inventory.

## Checks

~~~powershell
python -B tests/check.py
python -B streamlit_app/tests/test_app.py
~~~

Optional UI regression test with Edge installed and the app running on the default port in another terminal.

~~~powershell
python -m pip install playwright
$env:APP_URL="http://localhost:8501"
python -B streamlit_app/tests/browser.py
~~~

This application is developed for academic research and educational purposes only. It is not a clinically validated diagnostic system.

## Updated research results

Home, Model Performance, and Research Comparison show the 98.77% exploratory smoothed stack, based on results/tables/followup_highlights.csv and results/stability/predictions.csv. The Prediction Center and Explainable AI retain the separate ANN demonstration. The scientific PDF now starts with an updated results page; the six historical pages remain unchanged.
