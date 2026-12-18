from core import *
from joblib import Parallel, delayed


def one_run(seed, method, h=15, part=(70, 15, 15), fold=None, explore=False):
    start = perf_counter()
    if fold is not None:
        pool, test = folds[fold]
        train, val = train_test_split(
            pool, test_size=0.15, random_state=seed, stratify=y[pool]
        )
    elif method == "SCG 399":
        pool, test = train_test_split(
            np.arange(len(y)), test_size=170, random_state=seed
        )
        train, rest = train_test_split(pool, test_size=120, random_state=seed + 1)
        val = rest[:60]
    else:
        train, val, test = split_3way(seed, part, not method.startswith("SCG"))
    if method.startswith("SCG"):
        predict, hist, epoch = scg(
            train, val, h, seed, "tanh" if method == "SCG tanh" else "logistic"
        )
    elif method == "Adam":
        model, scale, history, b = train_ann(
            X[train], y[train], X[val], y[val], h, seed
        )
        predict = lambda i: model.predict_proba(scale.transform(X[i]))[:, 1]
        epoch = b + 1
    else:
        model = make_pipeline(
            StandardScaler() if method == "Regularized" else MinMaxScaler((-1, 1)),
            MLPClassifier(
                (h,),
                activation="logistic",
                solver="lbfgs" if method == "Regularized" else method,
                alpha=0.1 if method == "Regularized" else 0.0001,
                max_iter=500,
                random_state=seed,
            ),
        )
        model.fit(X[train], y[train])
        predict = lambda i: model.predict_proba(X[i])[:, 1]
        epoch = model[-1].n_iter_
    acc = lambda i: np.mean((predict(i) > 0.5) == y[i])
    row = dict(
        model=method,
        seed=seed,
        width=h,
        partition="/".join(map(str, part)) if fold is None else "CV",
        train=acc(train),
        validation=acc(val),
        epoch=epoch,
        ntrain=len(train),
        nval=len(val),
    )
    if not explore:
        row.update(metrics(y[test], predict(test)), ntest=len(test))
        if seed == 100 and method == "SCG":
            hist.to_csv(T / "history.csv", index=False)
            pd.concat(
                [
                    pd.DataFrame(dict(group=name, target=y[i], score=predict(i), row=i))
                    for i, name in zip(
                        [train, val, test], ["Train", "Validation", "Test"]
                    )
                ]
            ).to_csv(T / "example.csv", index=False)
    return dict(**row, seconds=perf_counter() - start)


def one_fold(k, method):
    return one_run(k, method, fold=k)


def replay():
    jobs = Parallel(n_jobs=int(os.getenv("JOBS", 4)))
    runs = range(100, 103 if FAST else 130)
    for name, items in [
        (
            "runs",
            (
                delayed(one_run)(s, m)
                for m in [
                    "SCG",
                    "Adam",
                    "SCG 399",
                    "SCG tanh",
                    "sgd",
                    "lbfgs",
                    "Regularized",
                ]
                for s in runs
            ),
        ),
        (
            "cv",
            (
                delayed(one_fold)(k, m)
                for k in range(len(folds))
                for m in ["Adam", "SCG"]
            ),
        ),
        (
            "sweep",
            (
                delayed(one_run)(s, "SCG", h, p, explore=True)
                for p in PARTITIONS
                for h in range(10, 21)
                for s in range(1 if FAST else 10)
            ),
        ),
    ]:
        if (T / (name + ".csv")).exists():
            continue
        table = pd.DataFrame(jobs(items))
        table.to_csv(T / (name + ".csv"), index=False)
        print(table.groupby("model").mean(numeric_only=True).T, flush=True)


if __name__ == "__main__":
    replay()
