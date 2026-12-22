"""Check cross-artifact consistency for the updated project (saved data only)."""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from pypdf import PdfReader

root=Path(__file__).resolve().parents[1]
h=pd.read_csv(root/"results/tables/followup_highlights.csv").set_index("stage")
best=h.loc["Smoothed stack"]
assert np.isclose(best.accuracy,0.987687969924812)
assert (best.correct,best.errors,best.fp,best.fn)==(562,7,2,5)
assert best.accuracy>.987 and best.gain_pp>=.47
stats=pd.read_csv(root/"results/tables/followup_statistics.csv").set_index("comparison").loc["Original stack"]
assert (stats.corrected,stats.regressed,stats.both_correct,stats.both_wrong)==(3,0,559,7)
assert np.isclose(stats.mcnemar_p,.25) and np.isclose(stats.corrected_t_p,.209465,atol=1e-6)
assert stats.ci_low_pp<0<stats.ci_high_pp
assert hashlib.sha256((root/"data/wdbc.data").read_bytes()).hexdigest()=="d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"
for rel in ("main.ipynb","notebooks/07_final_evaluation.ipynb","notebooks/08_followup_accuracy.ipynb","notebooks/09_smoothed_stacking.ipynb"):
    doc=json.loads((root/rel).read_text(encoding="utf-8"))
    outputs=" ".join("".join(o.get("text",[])) for c in doc["cells"] for o in c.get("outputs",[]) if o["output_type"]=="stream")
    assert "98.77%" in outputs or "98.7688%" in outputs, rel
for rel in ("README.md","report/study.md","report/study.html"):
    assert "98.77%" in (root/rel).read_text(encoding="utf-8")
pdf=PdfReader(root/"report/study.pdf")
frozen=PdfReader(root/"report/study_frozen.pdf")
assert "98.77%" in pdf.pages[0].extract_text() and "p=0.250" in pdf.pages[0].extract_text()
assert len(pdf.pages)==len(frozen.pages)+1
assert all(p.extract_text()==q.extract_text() for p,q in zip(pdf.pages[1:],frozen.pages))
print("Verified updated report, all four notebooks, highlights, original data hash and frozen report pages.")
