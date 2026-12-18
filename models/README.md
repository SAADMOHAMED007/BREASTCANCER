# Model inventory

Ten fitted tuned ANN estimators are stored with their fold records in results/experiments/fold0 through fold9, named ann.joblib. The JSON beside each file gives the selected parameters and inner accuracy. The outer split indices are recoverable from src/core.py. Run tests/check.py to restore each trusted estimator and verify its decisions. The saved models are for audit only. Each model saw a different development sample. There is no externally validated deployment model.
