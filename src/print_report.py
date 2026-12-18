"""Verify and render the full-run manuscript locally."""

from pathlib import Path
import csv, markdown

root = Path(__file__).resolve().parents[1]
p = root / "report/study.md"
s = p.read_text(encoding="utf-8-sig")
rows = list(csv.DictReader(open(root / "results/tables/comparison.csv")))
for line in s.splitlines():
    if " ± " not in line or not line.startswith("|") or "Accuracy" in line:
        continue
    a, b = line.split("|")[1:3]
    m = {"ANOVA + LR": "FS ANOVA"}.get(a.strip(), a.strip())
    r = next(
        x
        for x in rows
        if x["model"] == m and ("repeats" in x["protocol"]) == ("30 splits" in b)
    )
    val = lambda key: float(r[key])
    result = f"|{a}|{b}| {100 * val('accuracy'):.2f} ± {100 * val('sd'):.2f} | {100 * val('sensitivity'):.2f} | {100 * val('specificity'):.2f} | {100 * val('f1'):.2f} | {val('auc'):.3f} | {r['fn']} / {r['fp']} |"
    s = s.replace(line, result)
p.write_text(s, encoding="utf8")
html = markdown.markdown(s, extensions=["tables"])
style = """<!doctype html><html lang=en><meta charset=utf-8><title>WDBC | Reproduction study</title><style>
@page{size:A4;margin:17mm 16mm}
body{color:#1b3548;font:11pt/1.47 Georgia;margin:auto;max-width:910px;padding:2em}
h1,h2,table,strong{font-family:Arial,sans-serif}
h1{border-top:7px solid #168577;padding-top:22px;color:#11314b;font-size:29pt;line-height:1.08}
h2{color:#136760;font-size:15pt;break-after:avoid;margin-top:1.15em}
strong,a{color:#14696d}img{width:100%;max-height:73mm;object-fit:contain}
table{width:100%;border-collapse:collapse;font-size:8.4pt;break-inside:avoid}
td,th{padding:6px 4px;border-bottom:1px solid #a9c6ca}
th{background:#123651;color:white}tr:nth-child(even){background:#eaf4f5}
@media print{body{padding:0;font-size:10pt;print-color-adjust:exact}p{orphans:3;widows:3}}
</style><body>"""
p.with_suffix(".html").write_text(style + html + "</body></html>", encoding="utf8")
