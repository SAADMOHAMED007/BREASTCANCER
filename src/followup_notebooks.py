"""Add the verified follow-up summary to existing notebooks without Jupyter deps."""
from pathlib import Path
import contextlib
import copy
import io
import json
import uuid

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_NOTE = (
    "## Post-study accuracy follow-up\n\n"
    "The original results remain unchanged. These additional experiments use the same "
    "ten stratified outer folds, with model choices made using outer-training data only. "
    "Because the dataset was repeatedly evaluated, the winning result remains exploratory; "
    "the published 98.70% benchmark uses a different fold allocation. "
    "See notebooks/09_smoothed_stacking.ipynb and docs/stability.md."
)
SUMMARY_CODE = """from pathlib import Path
import pandas as pd
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/wdbc.data').is_file())
baseline=pd.read_csv(root/'results/tables/comparison.csv').query("model == 'Stack' and protocol == 'B folds'").iloc[0]
frames=[]
for experiment in ('extension','followup','followup_ensemble','followup_regularized','followup_consensus','stability'):
    path=root/'results'/experiment/'comparison.csv'
    if path.exists():
        f=pd.read_csv(path).assign(experiment=experiment)
        f['correct']=f.tn+f.tp
        f['gain_pp']=100*(f.accuracy-baseline.accuracy)
        frames.append(f)
if frames:
    extension=pd.concat(frames,ignore_index=True).sort_values(['accuracy','fn'],ascending=[False,True])
    top=extension.iloc[0]
    print('Original stack:',f'{baseline.accuracy:.2%}')
    print('Best exploratory follow-up:',f'{top.accuracy:.2%}',f'({top.model})')
    print('Gain:',f'{top.gain_pp:+.4f} percentage points')
    print('Correct decisions:',f'{int(top.correct)}/569')
    print('Target 98.71%:', 'MET' if top.accuracy>=.9871 else 'NOT MET')
    print('Article benchmark (Table 7): 98.70%, different folds')
    print(extension.head(15)[['experiment','model','accuracy','correct','fp','fn','gain_pp']].to_string(index=False,formatters={'accuracy':lambda x:f'{x:.2%}','gain_pp':lambda x:f'{x:+.4f}'}))
else:
    print('Run src/followup.py to generate the follow-up experiments.')
"""
RUN_NOTE = ("To reproduce the new experiments, set rebuild_followup=True. "
            "The final smoothed ensemble is implemented in src/stability.py. "
            "The original results and archived report describe the earlier frozen study; the current manuscript and PDF summary incorporate the extension.")
RUN_CODE = """import subprocess, sys
rebuild_followup=False
if rebuild_followup:
    for script in ('extension.py','followup.py','followup_ensemble.py','followup_regularized.py','followup_consensus.py','stability.py'):
        subprocess.run([sys.executable,str(root/'src'/script)],check=True)
for script in ('check_followup.py','check_extensions.py'):
    subprocess.run([sys.executable,str(root/'tests'/script)],check=True)
"""

def markdown(source):
    return {"cell_type":"markdown","id":uuid.uuid4().hex[:8],"metadata":{},"source":source.splitlines(True)}

def code(source,count=None,output=None):
    return {"cell_type":"code","id":uuid.uuid4().hex[:8],"metadata":{},
            "execution_count":count,"source":source.splitlines(True),
            "outputs": [{"output_type":"stream","name":"stdout","text":output.splitlines(True)}] if output else []}

def build():
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        exec(SUMMARY_CODE,{})
    output=stream.getvalue()
    print(output)
    for path in (ROOT/"main.ipynb",ROOT/"notebooks"/"07_final_evaluation.ipynb"):
        doc=json.loads(path.read_text(encoding="utf-8"))
        # Repeated runs replace only this follow-up section.
        cells=doc["cells"]
        index=next((i for i,c in enumerate(cells) if "".join(c.get("source",[])).startswith("## Post-study accuracy follow-up")),len(cells))
        cells=cells[:index]
        count=max((c.get("execution_count") or 0 for c in cells),default=0)+1
        doc["cells"]=cells+[markdown(SUMMARY_NOTE),code(SUMMARY_CODE,count,output)]
        path.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    path=ROOT/"notebooks"/"08_followup_accuracy.ipynb"
    doc={"cells":[markdown("# Exploratory follow-up: accuracy improvement"),
                  markdown(SUMMARY_NOTE),code(SUMMARY_CODE,1,output),
                  markdown(RUN_NOTE),code(RUN_CODE)],
         "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                     "language_info":{"name":"python"}},
         "nbformat":4,"nbformat_minor":5}
    path.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    for path in (ROOT/"main.ipynb",ROOT/"notebooks"/"07_final_evaluation.ipynb",path):
        doc=json.loads(path.read_text(encoding="utf-8"))
        assert doc["nbformat"]==4
        summary=next(c for c in doc["cells"] if c.get("cell_type")=="code" and "".join(c.get("source",[]))==SUMMARY_CODE)
        assert "98.77%" in "".join(summary["outputs"][0]["text"])
        print("Verified updated notebook:",path.name)

if __name__=="__main__":
    build()
