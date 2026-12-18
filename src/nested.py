"""The outer test indices enter scoring only. All choices use inner predictions."""

from design import *
from legacy import models
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from joblib import Parallel, delayed, dump
import optuna, json, warnings
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier, Pool
from imblearn.ensemble import RUSBoostClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
lr = LogisticRegression(max_iter=1000)


def scaled(m):
    return make_pipeline(StandardScaler(), m)


def evaluate(k):
    dest = E / f"fold{k}"
    dest.mkdir(exist_ok=True)
    if (dest / "done").exists():
        return
    tr, te = folds[k]
    x, t = X[tr], y[tr]
    inner = list(
        StratifiedKFold(2 if FAST else 5, shuffle=True, random_state=42).split(x, t)
    )
    logs, rows, preds, importance, effects = [], [], [], [], []

    def record(name, params, scores, seconds):
        logs.append(
            dict(
                model=name,
                params=str(params),
                validation=np.mean(scores),
                scores=json.dumps(list(map(float, scores))),
                seconds=seconds,
            )
        )
        return np.mean(scores)

    def test(name, m, spent=0, fit=True):
        start = perf_counter()
        if fit:
            m.fit(x, t)
        label = m.predict(X[te])
        if name == "Hard vote":
            score = m.transform(X[te]).mean(axis=1)
        elif hasattr(m, "decision_function"):
            score = m.decision_function(X[te])
        else:
            score = m.predict_proba(X[te])[:, 1]
        rows.append(
            dict(
                model=name,
                **metrics(y[te], score, label),
                seconds=spent + perf_counter() - start,
                parameters=str(m),
            )
        )
        preds.extend(
            dict(model=name, row=i, target=y[i], prediction=p, score=s)
            for i, p, s in zip(te, label, score)
        )
        if name in [
            "Tuned ANN",
            "Tuned SVM",
            "Tuned LR",
            "Tuned Extra",
            "Quadratic SVM",
            "ANN reference",
        ]:
            result = permutation_importance(
                m,
                X[te],
                y[te],
                scoring="accuracy",
                n_repeats=2 if FAST else 8,
                random_state=42,
            )
            importance.extend(
                dict(model=name, feature=a, drop=b, coefficient=c)
                for a, b, c in zip(
                    features,
                    result.importances_mean,
                    m[-1].coef_[0] if name == "Tuned LR" else np.full(30, np.nan),
                )
            )
            if name == "Tuned ANN":
                dump(m, dest / "ann.joblib")
        if name == "CatBoost":
            shap = m.get_feature_importance(
                Pool(X[te], label=y[te]), type="ShapValues", thread_count=1
            )
            importance.extend(
                dict(model=name, feature=a, shap=b)
                for a, b in zip(features, abs(shap[:, :-1]).mean(0))
            )

    def search(name, est, grid, n=None):
        start = perf_counter()
        args = dict(cv=inner, scoring="accuracy", error_score="raise")
        tool = (
            GridSearchCV(est, grid, **args)
            if not n
            else RandomizedSearchCV(
                est, grid, n_iter=2 if FAST else n, random_state=9, **args
            )
        )
        tool.fit(x, t)
        duration = perf_counter() - start
        res = tool.cv_results_
        for i, p in enumerate(res["params"]):
            record(
                name,
                p,
                [res[f"split{j}_test_score"][i] for j in range(len(inner))],
                len(inner) * (res["mean_fit_time"][i] + res["mean_score_time"][i]),
            )
        test(name, tool.best_estimator_, duration, False)

    def validate(name, params, est):
        start = perf_counter()
        scores = cross_val_score(
            est, x, t, cv=inner, scoring="accuracy", error_score="raise"
        )
        record(name, params, scores, perf_counter() - start)
        return scores

    # Validate one setting for each L9 row and predict the best combination of levels.
    candidates = []
    values = []

    def add(name, p):
        m = Stopped(p) if p.get("solver") == "adam" else ann(**p)
        scores = validate(name, p, m)
        candidates.append((scores.mean(), m, p))
        return scores

    for row in oa:
        p = {f: levels[f][i] for f, i in zip(levels, row)}
        values.append(snr(add("L9", p)))
    choice = {}
    for factor, col in zip(levels, oa.T):
        means = [np.mean(np.array(values)[col == i]) for i in range(3)]
        choice[factor] = levels[factor][np.argmax(means)]
        for level, v in zip(levels[factor], means):
            effects.append(
                dict(
                    factor=factor,
                    level=str(level),
                    snr=v,
                    delta=np.ptp(means),
                    chosen=level == choice[factor],
                )
            )
    add("Confirmation", choice)
    test("Taguchi ANN", ann(**choice), sum(z["seconds"] for z in logs))
    for label, p in [
        ("reference", {}),
        ("weak L2", dict(alpha=0.0001)),
        ("tanh", dict(activation="tanh")),
        ("two layers", dict(depth=2)),
        ("selected", dict(selected=True)),
        ("range", dict(scale="range")),
    ]:
        add("ANN " + label, p)
        test("ANN " + label, ann(**p))

    def trial(a):
        p = dict(
            width=a.suggest_int("width", 8, 32, step=4),
            activation=a.suggest_categorical(
                "activation", ["relu", "logistic", "tanh"]
            ),
            alpha=a.suggest_float("alpha", 0.001, 3, log=True),
            depth=a.suggest_int("depth", 1, 2),
            solver=a.suggest_categorical("solver", ["adam", "lbfgs"]),
        )
        if p["solver"] == "adam":
            p.update(
                rate=a.suggest_float("rate", 0.001, 0.02, log=True),
                batch=a.suggest_categorical("batch", [32, 128]),
                patience=a.suggest_int("patience", 5, 12),
            )
        return add("TPE", p).mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=17, n_startup_trials=5),
    )
    study.optimize(trial, n_trials=2 if FAST else 12)
    winner = max(candidates, key=lambda z: z[0])
    test("Tuned ANN", winner[1], sum(z["seconds"] for z in logs))
    (dest / "choice.json").write_text(
        json.dumps(dict(taguchi=choice, tuned=winner[2], validation=winner[0]))
    )
    for name, m in models.items():
        test(name, scaled(clone(m)))
    extra = ExtraTreesClassifier(random_state=0, n_jobs=1)
    gb = GradientBoostingClassifier(random_state=0)
    for name, m in {
        "Dummy": DummyClassifier(strategy="prior"),
        "Logistic": scaled(lr),
        "LDA": scaled(LinearDiscriminantAnalysis()),
        "Random forest": RandomForestClassifier(random_state=0),
        "Extra trees": extra,
        "Gradient boosting": gb,
        "RUSBoost": RUSBoostClassifier(random_state=0),
        "RBF": scaled(SVC()),
        "MLP": scaled(MLPClassifier(random_state=0, max_iter=500)),
        "LightGBM": LGBMClassifier(n_jobs=1, verbosity=-1, random_state=0),
        "XGBoost": XGBClassifier(n_jobs=1, random_state=0),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
            random_seed=0,
        ),
    }.items():
        test(name, clone(m))
    search(
        "Tuned LR",
        scaled(lr),
        dict(
            logisticregression__C=[0.01, 0.1, 1, 10],
            logisticregression__class_weight=[None, "balanced"],
        ),
    )
    search(
        "Tuned SVM",
        scaled(SVC()),
        [
            dict(
                svc__kernel=["poly"],
                svc__C=[0.25, 1, 4],
                svc__degree=[2, 3],
                svc__coef0=[0.5, 1],
                svc__gamma=["scale", 0.01],
            ),
            dict(
                svc__kernel=["rbf"],
                svc__gamma=["scale", 0.01, 0.003],
                svc__C=[1, 5, 20],
            ),
        ],
        20,
    )
    for label, m in [("Extra", extra), ("GB", gb)]:
        search(
            "Tuned " + label,
            m,
            dict(
                max_depth=[2, 4, 8],
                n_estimators=[40, 100, 150],
                max_features=["sqrt", 0.8],
            ),
            6,
        )
    for key in selectors(10):
        search(
            "FS " + key,
            make_pipeline(StandardScaler(), selectors(10)[key], clone(lr)),
            {
                make_pipeline(selectors(10)[key]).steps[0][0]: [
                    selectors(i)[key] for i in [10, 20]
                ]
            },
        )
    # Independent fixed library avoids feeding globally tuned models into the stack.
    members = [
        ("lr", scaled(clone(lr))),
        (
            "svm",
            CalibratedClassifierCV(scaled(SVC(kernel="poly", degree=2, coef0=1)), cv=3),
        ),
        ("ann", ann()),
        ("trees", ExtraTreesClassifier(n_estimators=50, random_state=0)),
    ]
    test("Stack", StackingClassifier(members, cv=inner, stack_method="predict_proba"))
    for mode in ["soft", "hard"]:
        search(
            mode.title() + " vote",
            VotingClassifier(members, voting=mode),
            {"weights": [(1, 1, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1)]},
        )
    search(
        "Weighted",
        VotingClassifier(members, voting="soft"),
        {"weights": [(2, 2, 1, 0), (1, 3, 2, 1), (2, 1, 3, 1), (1, 1, 1, 2)]},
    )
    for file, data in zip(
        ["scores", "predictions", "search", "importance", "effects"],
        [rows, preds, logs, importance, effects],
    ):
        pd.DataFrame(data).assign(fold=k).to_csv(dest / (file + ".csv"), index=False)
    (dest / "done").touch()
    print("Completed", k, flush=True)


def run():
    Parallel(n_jobs=int(os.getenv("JOBS", 4)))(
        delayed(evaluate)(k) for k in range(len(folds))
    )
    for file in ["scores", "predictions", "search", "importance", "effects"]:
        pd.concat(
            [pd.read_csv(E / f"fold{k}" / (file + ".csv")) for k in range(len(folds))]
        ).to_csv(T / (file + ".csv"), index=False)


if __name__ == "__main__":
    run()
