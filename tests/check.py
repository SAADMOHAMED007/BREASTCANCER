import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from design import *

for seed in range(100, 130):
    for part in PARTITIONS:
        a, b, c = split_3way(seed, part)
        assert len(np.unique(np.r_[a, b, c])) == len(a) + len(b) + len(c) == 569
for k, (a, b) in enumerate(folds):
    assert not set(a) & set(b)
    for i, j in StratifiedKFold(2 if FAST else 5, shuffle=True, random_state=42).split(
        X[a], y[a]
    ):
        assert not set(a[i]) & set(a[j]) and not set(a[j]) & set(b)
assert np.isclose(snr([1, 1]), 40)
assert metrics(np.array([0, 0, 1, 1]), np.array([0.2, 0.1, 0.3, 0.8]))["fn"] == 1
rng = np.random.default_rng(5)
w = rng.normal(size=3 * 33 + 2)
for act in ["logistic", "tanh"]:

    def f(v):
        return objective(v, StandardScaler().fit_transform(X[:20]), y[:20], 3, act)

    numeric = np.array(
        [(f(w + d)[0] - f(w - d)[0]) / 2e-6 for d in np.eye(len(w)) * 1e-6]
    )
    assert np.max(abs(f(w)[1] - numeric)) < 1e-7
print("Gradient, splits, OA, SNR and positive-class tests passed.")
for file, n in [
    ("runs", 7 * (3 if FAST else 30)),
    ("cv", 2 * len(folds)),
    ("sweep", 44 if FAST else 440),
]:
    q = pd.read_csv(T / (file + ".csv"))
    assert len(q) == n and q.notna().all().all()
    if file == "sweep":
        assert "accuracy" not in q
    else:
        assert np.allclose(q.accuracy, (q.tp + q.tn) / q.ntest)
if (T / "predictions.csv").exists():
    scores = pd.read_csv(T / "scores.csv").set_index(["model", "fold"])
    preds = pd.read_csv(T / "predictions.csv")
    for m, g in preds.groupby("model"):
        assert sorted(g.row) == list(range(569))
        for k, r in g.groupby("fold"):
            assert np.array_equal(r.row, folds[k][1]) and np.array_equal(
                y[r.row], r.target
            )
            for key, v in metrics(
                r.target.to_numpy(), r.score.to_numpy(), r.prediction.to_numpy()
            ).items():
                assert np.isclose(scores.loc[(m, k), key], v)
    print("Recomputed every outer metric for", preds.model.nunique(), "models.")

if not FAST:
    import json
    from joblib import load

    published = pd.read_csv(ROOT / "results/tables/published_1.csv").iloc[:, 1:]
    assert published.shape == (21, 20) and 21 % 4 != 0
    assert published.iloc[18].equals(published.iloc[20])
    search = pd.read_csv(T / "search.csv")
    assert len(search) == 920
    assert all(len(json.loads(s)) == 5 for s in search.scores)
    assert len(scores) == 530
    for k, (_, te) in enumerate(folds):
        ann_model = load(E / f"fold{k}" / "ann.joblib")
        saved = preds[(preds.model == "Tuned ANN") & (preds.fold == k)]
        assert np.array_equal(ann_model.predict(X[te]), saved.prediction)
    print("Verified 920 search records, saved ANN decisions and published matrix.")
