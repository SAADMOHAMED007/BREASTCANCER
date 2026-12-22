"""Create a selectable-text executive update and append the frozen report.

Fallback when native HTML-to-PDF printing is unavailable. The complete
integrated manuscript remains report/study.md and report/study.html.
"""
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
import pandas as pd

root=Path(__file__).resolve().parents[1]
h=pd.read_csv(root/"results/tables/followup_highlights.csv")
old,expanded,vote,final=[r for _,r in h.iterrows()]
stats=pd.read_csv(root/"results/tables/followup_statistics.csv").set_index("comparison").loc["Original stack"]
W,H=595.28,841.89
scale=2
preview=Image.new("RGB",(round(W*scale),round(H*scale)),"white")
draw=ImageDraw.Draw(preview)
fontdir=Path(r"C:\Windows\Fonts")
navy="#14364B"; teal="#137B72"; gray="#425867"; light="#EAF4F5"; line="#CFDEE0"
commands=[]
def rgb(hex):
    return " ".join(f"{int(hex[i:i+2],16)/255:.5f}" for i in (1,3,5))
def font(size,bold=False):
    return ImageFont.truetype(str(fontdir/("arialbd.ttf" if bold else "arial.ttf")),round(size*scale))
def escaped(s):
    return s.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")
def text(s,x,y,size=11,bold=False,color=navy):
    # y is baseline on PDF and preview.
    commands.append(f"BT /{'F2' if bold else 'F1'} {size} Tf {rgb(color)} rg 1 0 0 1 {x:.2f} {H-y:.2f} Tm ({escaped(s)}) Tj ET")
    draw.text((round(x*scale),round(y*scale)),s,font=font(size,bold),fill=color,anchor="ls")
def rect(x,y,w,h,color):
    commands.append(f"{rgb(color)} rg {x:.2f} {H-y-h:.2f} {w:.2f} {h:.2f} re f")
    draw.rectangle((round(x*scale),round(y*scale),round((x+w)*scale),round((y+h)*scale)),fill=color)
def wrap(s,width,size,bold=False):
    f=font(size,bold)
    words=s.split()
    out=[]; current=""
    for word in words:
        check=(current+" "+word).strip()
        if f.getlength(check)/scale>width and current:
            out.append(current); current=word
        else: current=check
    if current: out.append(current)
    return out
def para(s,x,y,width=507,size=10.7,leading=14,bold=False,color=gray):
    for ln in wrap(s,width,size,bold):
        text(ln,x,y,size,bold,color)
        y+=leading
    return y
def heading(s,y):
    text(s,44,y,14,True,teal)
    return y+21
rect(44,39,507,6,teal)
text("WDBC REPRODUCTION STUDY",44,68,11,True,teal)
text("Updated accuracy evaluation",44,100,23,True)
text("Post-study exploratory extension | Same 10 outer folds",44,122,10.5,False,gray)
rect(44,141,507,83,light)
text(f"{final.accuracy:.2%}",58,178,30,True,teal)
text("Mean cross-validation accuracy",58,199,11,True)
text(f"+{final.gain_pp:.3f} percentage points",321,171,13,True)
text(f"{int(final.correct)}/569 correct | {int(final.errors)} errors",321,192,11,False,gray)
text("Published ten-fold benchmark: 98.70%",58,215,9.5,False,gray)
y=heading("What changed?",251)
y=para("The original stack combined four base models and achieved 98.24%. The follow-up searches seven representations of the same measured features and 29 preprocessing/model families. For each family, three hyperparameter settings are selected by five-fold inner validation.",44,y)
y=para("Normalize the three decision margins using standard deviations learned from inner out-of-fold predictions, then average them. A logistic regression meta-model learns from the 29 averaged scores. Refit the selected base models on outer training data and evaluate the held-out fold.",44,y+5)
y=heading("Results on matched outer folds",y+15)
# Table with readable compact columns
cols=[56,284,365,443,505]
headers=["Procedure","Mean CV","Correct","FP","FN"]
rect(44,y-13,507,22,navy)
for x,label in zip(cols,headers): text(label,x,y+1,9.5,True,"#FFFFFF")
y+=24
for idx,r in h.iterrows():
    rect(44,y-12,507,22,light if idx%2==0 or idx==3 else "#FFFFFF")
    vals=[r.stage,f"{r.accuracy:.2%}",f"{int(r.correct)}/569",str(int(r.fp)),str(int(r.fn))]
    for x,v in zip(cols,vals): text(v,x,y+1,10,idx==3,teal if idx==3 else navy)
    y+=22
y=para("Smoothed stack: mean malignant sensitivity 97.66%, specificity 99.44%, F1 98.35%, ROC-AUC 0.9973. Three fewer errors than the original stack; no observations were removed.",44,y+12)
y=heading("Interpretation and limitations",y+13)
y=para("The 98.77% observed mean exceeds the article's 98.70% Table 7 benchmark numerically. The published folds are unknown and several procedures were compared after examining WDBC. This is not independent verification of superiority or clinical validation. The 98.80% mean in Table 3 uses a different, repeated-test protocol and was not reproduced.",44,y)
y=para(f"Paired diagnostics: three corrected cases, no regressions. McNemar p={stats.mcnemar_p:.3f}; corrected t-test p={stats.corrected_t_p:.3f}, with a 95% interval from {stats.ci_low_pp:+.3f} to {stats.ci_high_pp:+.3f} points. The improvement is not statistically established.",44,y+4)
y=para("Reproduce: python src/stability.py; python tests/check_extensions.py. Full methodology: docs/stability.md. The following six pages preserve the original frozen study (before this extension). Its conclusions refer only to the original experiments.",44,y+8, size=9.7,leading=13)
assert y<802, y
rect(44,805,507,1,line)
text("Rahman et al. (2021), PeerJ Computer Science 7:e344 | Article Table 7",44,820,8.8,False,gray)
text("Updated summary",460,820,8.8,True,teal)
# Create vector PDF page with Base14 fonts and text streams.
w=PdfWriter()
p=w.add_blank_page(width=W,height=H)
def font_obj(name):
    return w._add_object(DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject(name),NameObject("/Encoding"):NameObject("/WinAnsiEncoding")}))
p[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):font_obj("/Helvetica"),NameObject("/F2"):font_obj("/Helvetica-Bold")})})
stream=DecodedStreamObject()
stream.set_data("\n".join(commands).encode("cp1252"))
p[NameObject("/Contents")]=w._add_object(stream)
w.add_outline_item(title="Updated result: 98.77% exploratory follow-up",page_number=0)
archive=PdfReader(root/"report/study_frozen.pdf")
for page in archive.pages: w.add_page(page)
w.add_outline_item(title="Original frozen study (historical results)",page_number=1)
w.add_metadata({"/Title":"WDBC reproduction study | Updated 98.77% accuracy follow-up","/Subject":"Exploratory follow-up and original frozen study"})
out=root/"report/study.pdf"
with out.open("wb") as file: w.write(file)
r=PdfReader(out)
assert len(r.pages)==len(archive.pages)+1
s=r.pages[0].extract_text()
assert "98.77%" in s and "562/569" in s and "98.70%" in s
if "--preview" in sys.argv:
    preview_path=root/"report"/"_updated_summary_preview.png"
    preview.save(preview_path)
    print("Preview:",preview_path)
print(f"Updated report: {len(r.pages)} pages")

