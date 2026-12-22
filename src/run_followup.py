"""Refresh the consolidated research package, or retrain explicitly."""
from pathlib import Path
import argparse
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
def invoke(path):
    subprocess.run([sys.executable,str(root/path)],cwd=root,check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--retrain",action="store_true",help="Rerun all exploratory experiments before refreshing")
    args=p.parse_args()
    if args.retrain:
        for name in ("extension","followup","followup_ensemble","followup_regularized","followup_consensus","stability"):
            invoke(f"src/{name}.py")
    for name in ("tests/check_followup.py","tests/check_extensions.py","tests/statistical_comparison.py","src/followup_summary.py","src/followup_notebooks.py","src/stability_notebook.py","src/print_report.py","src/print_updated_pdf.py","tests/check_integration.py"):
        invoke(name)
