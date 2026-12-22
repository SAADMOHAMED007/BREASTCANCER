"""Generate and execute revised notebooks, never the archival notebook."""

from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
import sys

root = Path(__file__).resolve().parents[1]
setup = """from pathlib import Path
import os,sys,subprocess
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/wdbc.data').is_file())
sys.path.insert(0,str(root/'src'))
from core import X,y,df,features,folds,T,F,E,FAST
from IPython.display import display,Image
import pandas as pd
import numpy as np
if not (T/'stack_importance.csv').exists():
    subprocess.run([sys.executable,str(root/'src/run.py')],check=True)
def table(name):
    return pd.read_csv(T/(name+'.csv'))
def figure(name):
    display(Image(filename=str(F/(name+'.png')),width=820))
print('Development preview' if FAST else 'Full protocol', X.shape, len(folds),'outer folds')
"""
parts = [
    (
        "01_data_exploration",
        "Data quality and morphology",
        [
            (
                "L’identifiant ne décrit pas la tumeur. Les trois blocs représentent la moyenne, l’erreur standard et la moyenne des trois plus grandes mesures. Vérifier les types et les valeurs manquantes avant toute transformation.",
                """display(df.diagnosis.value_counts(), df[features].head())
print(df.isna().sum().sum(), 'missing values,',df.duplicated().sum(),'duplicate rows')
display(table('description'))""",
            ),
            (
                "Les classes sont déséquilibrées. Le nuage montre des zones communes aux deux classes. Une valeur élevée peut être informative. La règle de 1,5 écart interquartile sert à repérer des cas, sans les supprimer.",
                "figure('overview')\nfigure('distributions')",
            ),
            (
                "Le rouge indique une relation positive. Rayon, périmètre et aire décrivent en partie la même information. Cette carte est descriptive. Le choix des variables sera refait dans chaque pli.",
                "figure('correlation')",
            ),
        ],
    ),
    (
        "02_article_reproduction",
        "Protocol A · network reconstruction",
        [
            (
                "La couche cachée transforme les 30 mesures. Softmax donne deux probabilités dont la somme vaut 1. Une prédiction fausse et certaine augmente fortement la perte.",
                """from core import split_3way,scg,train_ann
from replay import replay,one_run,one_fold
replay()
print([len(i) for i in split_3way(100,(70,15,15),False)])
figure('architecture')""",
            ),
            (
                "Les courbes utilisent la graine 100 fixée à l’avance. La ligne verticale indique la perte de validation minimale. Les erreurs proches de zéro correspondent à des probabilités proches des étiquettes. La diagonale des matrices indique les bonnes décisions.",
                "figure('learning')\nfigure('example')",
            ),
            (
                "Chaque ligne correspond à une simulation. Les mêmes observations reviennent dans plusieurs tests. L’écart-type décrit la variabilité. Comparer aussi la validation et les plis.",
                """runs=table('runs')
display(runs.groupby('model')[['train','validation','accuracy']].agg(['mean','std']))
display(runs.query("model=='SCG'"),table('cv'))
print(runs.query("model=='Adam' and accuracy>=0.988").shape[0],'Adam runs at target')""",
            ),
        ],
    ),
    (
        "03_taguchi_optimization",
        "Factorial sweep and orthogonal design",
        [
            (
                "Les 44 combinaisons utilisent seulement la validation pour comparer les largeurs. Sur chaque courbe, observer si le maximum se situe à 15. Le rapport signal sur bruit pénalise les scores faibles.",
                "display(table('factorial'))\nfigure('sweep')",
            ),
            (
                "Avec 21 essais, quatre couples binaires ne peuvent pas être aussi fréquents. Dans L9, chaque couple de niveaux apparaît une fois. Le rang dépend de l’amplitude moyenne des effets. Le niveau choisi peut varier entre les plis.",
                """from design import oa,levels,snr
display(pd.DataFrame(oa,columns=levels.keys()),table('ranking'))
display(table('search').query("model=='Confirmation'"))
figure('effects')""",
            ),
        ],
    ),
    (
        "04_advanced_models",
        "Classifiers and ensembles",
        [
            (
                "Tous les modèles voient les mêmes plis externes. Le modèle majoritaire ignore les cas malins. Les points bleus montrent la dispersion entre plis et le losange donne la moyenne.",
                """from legacy import models
print(list(models))
scores=table('scores')
display(scores.groupby('model')[['accuracy','sensitivity','specificity']].mean().sort_values('accuracy',ascending=False))
figure('models')""",
            ),
            (
                "Le vote dur compte les décisions. Le vote doux combine les probabilités. Pour l’empilement, chaque ligne servant au second modèle reçoit une prédiction obtenue sans cette ligne. Comparer les faux négatifs.",
                """display(table('comparison').query("model in ['Hard vote','Soft vote','Weighted','Stack','Tuned ANN','Quadratic SVM']"))""",
            ),
        ],
    ),
    (
        "05_feature_selection",
        "Redundancy and dimension",
        [
            (
                "On garde la régression logistique pour isoler l’effet de la réduction. Chaque filtre apprend avec les données internes. PCA crée des axes et ne choisit pas de colonnes originales.",
                """from design import selectors
print(selectors(10))
display(table('search').query("model.str.startswith('FS')",engine='python').head(12))
figure('selection')""",
            )
        ],
    ),
    (
        "06_model_optimization",
        "Selection and controlled ANN changes",
        [
            (
                "Chaque ligne suit le meilleur score interne atteint dans un pli externe. Un plateau signifie que les essais suivants n’ont pas amélioré ce score. La recherche TPE utilise les essais précédents.",
                """import json
display(table('search').groupby('model').validation.agg(['size','mean','max']))
display(pd.DataFrame([json.loads((E/f'fold{k}'/'choice.json').read_text()) for k in range(len(folds))]))
figure('search')""",
            ),
            (
                "La référence a 15 neurones, une sigmoïde, une pénalité de 0,1 et L-BFGS. Comparer une seule modification à la fois. Les lignes Taguchi et Tuned combinent plusieurs changements.",
                "figure('ablation')",
            ),
        ],
    ),
    (
        "07_final_evaluation",
        "Matched comparisons and interpretation",
        [
            (
                "Un intervalle qui traverse zéro reste compatible avec un gain ou une perte. Le tableau utilise des proportions. Les comptes répétés ne sont pas des patients distincts.",
                """display(table('comparison'))
display(table('paired').query("model in ['Tuned ANN','Stack','Quadratic SVM']"))
figure('comparison')""",
            ),
            (
                "Lire la ligne 1 et la colonne 0 pour les faux négatifs. Une courbe ROC élevée ne garantit pas une bonne décision à un seuil donné.",
                "figure('outer')\ndisplay(table('errors').query(\"model=='Stack'\").iloc[:,:11])",
            ),
            (
                "Mélanger une variable dans le test mesure la baisse du score. Une variable corrélée peut prendre le relais. Ces résultats ne prouvent aucune causalité.",
                """figure('importance')
display(table('stack_importance').groupby('feature')['drop'].mean().nlargest(8))
display(table('importance_mean').dropna(subset=['shap']).nlargest(8,'shap'))""",
            ),
        ],
    ),
]
intro = (
    "main",
    "WDBC · from article to validation",
    [
        (
            "Ce carnet reprend le travail initial. Pour recalculer les étapes manquantes, lancer le script ci-dessous. Les résultats déjà calculés sont conservés. Les carnets 01 à 07 détaillent chaque étape.",
            """# To resume experiments and regenerate all figures, set rebuild to True.
rebuild=False
if rebuild:
    subprocess.run([sys.executable,str(root/'src/run.py')],check=True)
display(df.diagnosis.value_counts())
figure('overview')""",
        ),
        (
            "Le protocole A sépare la reproduction des améliorations. Observer la largeur des couches et les quatre répartitions. Le plan L9 du carnet 03 est une alternative vérifiée.",
            """figure('architecture')
figure('sweep')
display(table('ranking'))""",
        ),
        (
            "Le protocole B réserve le test externe à l’évaluation. Les cinq plis internes règlent les paramètres. Examiner les scores et les erreurs avant de discuter du classement.",
            """display(table('comparison').query("model in ['Adam','SCG','Regularized','Tuned ANN','Taguchi ANN','Quadratic SVM','Stack']"))
figure('ablation')
figure('outer')""",
        ),
        (
            "Les lignes correspondent à des protocoles différents. La comparaison principale associe les mêmes plis. Une différence positive ne suffit pas pour conclure à une supériorité. Voir le rapport et le guide oral.",
            """figure('comparison')
display(table('paired').query("model=='Tuned ANN'"))
figure('importance')""",
        ),
    ],
)
# Separate post-study follow-up. Do not overwrite the frozen protocol results.
from followup_notebooks import SUMMARY_NOTE, SUMMARY_CODE, RUN_NOTE, RUN_CODE
followup_section = (SUMMARY_NOTE, SUMMARY_CODE)
intro[2].append(followup_section)
parts[-1][2].append(followup_section)
parts.append(("08_followup_accuracy", "Exploratory follow-up: accuracy improvement", [
    followup_section,
    (RUN_NOTE, RUN_CODE),
]))
# Optional names allow updating specific notebooks without regenerating the others.
selected=set(sys.argv[1:])
for name, title, sections in [intro] + parts:
    if selected and name not in selected:
        continue
    path = (root if name == "main" else root / "notebooks") / (name + ".ipynb")
    doc = nb.v4.new_notebook(
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        }
    )
    doc.cells = [
        nb.v4.new_markdown_cell("# " + title + "\n\nWDBC · Academic benchmark | M = 1"),
        nb.v4.new_code_cell(setup),
    ]
    for i, (note, code) in enumerate(sections, 1):
        doc.cells.extend(
            [
                nb.v4.new_markdown_cell("### " + str(i) + "\n" + note),
                nb.v4.new_code_cell(code),
            ]
        )
    nb.write(doc, path)
    NotebookClient(doc, timeout=1200, kernel_name="python3").execute(
        cwd=str(path.parent)
    )
    nb.write(doc, path)
    print(name, "passed", flush=True)
