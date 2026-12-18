"""Run explicitly to build the deployment pipeline. No research scripts are run."""

import json
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from threadpoolctl import threadpool_limits
from research import ART, design, X, y, features, classes


def prepare():
    data = X.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    trials = []

    def evaluate(params):
        scores = cross_val_score(
            design.ann(**params),
            data,
            y,
            cv=cv,
            scoring="accuracy",
            error_score="raise",
        )
        trials.append(
            dict(params=params, scores=scores.tolist(), mean=float(scores.mean()))
        )
        return design.snr(scores)

    sn = np.array(
        [
            evaluate({f: design.levels[f][i] for f, i in zip(design.levels, row)})
            for row in design.oa
        ]
    )
    confirmation = {}
    for name, col in zip(design.levels, design.oa.T):
        confirmation[name] = design.levels[name][
            np.argmax([sn[col == i].mean() for i in range(3)])
        ]
    evaluate(confirmation)
    evaluate({})
    best = max(trials, key=lambda t: t["mean"])
    pipe = design.ann(**best["params"]).fit(data, y)
    ART.mkdir(exist_ok=True)
    joblib.dump(pipe, ART / "deployment.joblib")
    meta = dict(
        features=features,
        classes=classes,
        split_seed=42,
        network_seed=0,
        training_rows=len(y),
        trials=trials,
        selected=best["params"],
    )
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(best["params"], pipe)


if __name__ == "__main__":
    with threadpool_limits(1):
        prepare()
