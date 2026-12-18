"""Recover stack for post-hoc interpretation. Require exact decision agreement."""

from nested import *
from outputs import read, panels


def explain():
    pred = read("predictions")
    panels(pred, ["Tuned ANN", "Quadratic SVM", "Stack"], "outer")
    rows = []
    for k, (tr, te) in enumerate(folds):
        dest = E / f"fold{k}" / "stack.csv"
        if not dest.exists():
            members = [
                ("lr", scaled(clone(lr))),
                (
                    "svm",
                    CalibratedClassifierCV(
                        scaled(SVC(kernel="poly", degree=2, coef0=1)), cv=3
                    ),
                ),
                ("ann", ann()),
                ("trees", ExtraTreesClassifier(n_estimators=50, random_state=0)),
            ]
            inner = list(
                StratifiedKFold(2 if FAST else 5, shuffle=True, random_state=42).split(
                    X[tr], y[tr]
                )
            )
            stack = StackingClassifier(
                members, cv=inner, stack_method="predict_proba"
            ).fit(X[tr], y[tr])
            saved = pred[(pred.model == "Stack") & (pred.fold == k)]
            assert np.allclose(stack.decision_function(X[te]), saved.score)
            result = permutation_importance(
                stack, X[te], y[te], n_repeats=2 if FAST else 8, random_state=42
            )
            pd.DataFrame(
                dict(feature=features, drop=result.importances_mean, fold=k)
            ).to_csv(dest, index=False)
        rows.append(pd.read_csv(dest))
    pd.concat(rows).to_csv(T / "stack_importance.csv", index=False)


if __name__ == "__main__":
    explain()
