"""Build a standalone notebook displaying verified smoothed-stack results."""
import json, contextlib, io, uuid
from pathlib import Path

root=Path(__file__).resolve().parents[1]
def markdown(s):
    return {"cell_type":"markdown","id":uuid.uuid4().hex[:8],"metadata":{},"source":s.splitlines(True)}
def code(s,n,output=True):
    stream=io.StringIO()
    if output:
        with contextlib.redirect_stdout(stream):
            exec(s, env)
    return {"cell_type":"code","id":uuid.uuid4().hex[:8],"metadata":{},"execution_count":n if output else None,"source":s.splitlines(True),"outputs":[{"output_type":"stream","name":"stdout","text":stream.getvalue().splitlines(True)}] if output and stream.getvalue() else []}
env={}
cells=[
markdown("""# Smoothed stacking | WDBC follow-up

**98.77% mean 10-fold cross-validation accuracy (562/569 correct).**

The original 98.24% stack is preserved. The article's Table 7 reports 98.70% (ten-fold testing); the separate Table 3 reports 98.80% for 30 repeated runs. The new result exceeds the former numerically by 0.07 percentage points.

This is an exploratory follow-up using the same original outer folds, not independent validation or a claim of clinical utility.
"""),
code("""from pathlib import Path
import pandas as pd
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/wdbc.data').is_file())
original = pd.read_csv(root/'results/tables/comparison.csv').query("model == 'Stack' and protocol == 'B folds'").iloc[0]
summary = pd.read_csv(root/'results/stability/comparison.csv')
print('Original stack:', f'{original.accuracy:.4%}')
print('Article Table 7:', '98.70%')
print(summary[['model','accuracy','errors','fp','fn']].to_string(index=False, formatters={'accuracy':lambda x:f'{x:.4%}'}))
""",1),
markdown("""## What changed?

**Hyperparameter smoothing:** instead of choosing one best parameter setting in each family, choose the top three on five inner validation folds. Normalize their out-of-fold margins and average them to create a more stable family-level score. A logistic regression meta-model learns from 29 such family scores.

All preprocessing and candidate selection occurs within the outer training fold, and all outer test records stay held out. See `src/stability.py` and `src/followup.py`.
"""),
code("""best = summary.loc[summary.model == 'Smoothed stack (unweighted)'].iloc[0]
fold_scores = pd.read_csv(root/'results/stability/scores.csv').query("model == 'Smoothed stack (unweighted)'")
print(f"Mean CV accuracy: {best.accuracy:.4%}")
print(f"Improvement: {(best.accuracy-original.accuracy)*100:+.4f} percentage points")
print(f"Difference vs. article: {(best.accuracy-.987)*100:+.4f} percentage points")
print(f"Malignant sensitivity: {best.sensitivity:.2%}, specificity: {best.specificity:.2%}")
print(f"Correct: {int(best.tn+best.tp)}/569; false positives: {int(best.fp)}; false negatives: {int(best.fn)}")
print(fold_scores[['fold','accuracy','tn','fp','fn','tp']].to_string(index=False, formatters={'accuracy':lambda x:f'{x:.4%}'}))
""",2),
markdown("""## Reproduce the follow-up

Running the following cell retrains the smoothed ensemble. Set `rebuild=True` to run the full experiment. The saved predictions can be independently checked with `python tests/check_extensions.py`.
"""),
code("""import subprocess, sys
rebuild = False
if rebuild:
    subprocess.run([sys.executable,str(root/'src/stability.py')],check=True)
subprocess.run([sys.executable,str(root/'tests/check_extensions.py')],check=True)
""",3,False),
markdown("""## Interpretation

The original stack made ten errors and the new stack made seven. The numerical target is reached, but the score difference is small. The article's exact folds are not available and this is exploratory research on a repeatedly evaluated dataset. Do not claim proven superiority or external clinical validation.

[Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/) · [Method and limitations](../docs/stability.md)
""")]
doc={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
path=root/"notebooks"/"09_smoothed_stacking.ipynb"
path.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
assert json.loads(path.read_text(encoding="utf-8"))["nbformat"]==4
print("Created",path)
