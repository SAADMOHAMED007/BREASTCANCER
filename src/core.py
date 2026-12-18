"""Training and scoring shared by the corrected notebooks."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[key] = "1"
from pathlib import Path
from time import perf_counter
import copy
import numpy as np
import pandas as pd
from scipy.special import log_softmax, expit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path(__file__).resolve().parents[1]
FAST = os.getenv("MODE") == "fast"
OUT = ROOT / os.getenv("WDBC_OUTPUT", "preview" if FAST else "results")
T, E, F = [OUT / x for x in ("tables", "experiments", "figures")]
for directory in (T, E, F):
    directory.mkdir(exist_ok=True, parents=True)
features = [
    s + "_" + x
    for s in ("mean", "se", "worst")
    for x in "radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension".split()
]
df = pd.read_csv(ROOT / "data/wdbc.data", header=None)
assert df.shape == (569, 32)
df.columns = ["id", "diagnosis"] + features
X = df[features].to_numpy(float)
y = (df.diagnosis == "M").to_numpy(int)
assert df.diagnosis.value_counts().to_dict() == {"B": 357, "M": 212}
assert (
    df.id.is_unique
    and not df.isna().any().any()
    and np.isfinite(X).all()
    and X.min() >= 0
)
assert not df[features].duplicated().any()
folds = list(
    StratifiedKFold(3 if FAST else 10, shuffle=True, random_state=0).split(X, y)
)
PARTITIONS = [(50, 25, 25), (60, 20, 20), (70, 15, 15), (80, 10, 10)]
PATIENCE, MAX_EPOCHS, LEARNING_RATE, BATCH_SIZE = 10, 500, 0.005, 32


def metrics(ytrue, score, pred=None):
    if pred is None:
        pred = score > 0.5
    tn, fp, fn, tp = confusion_matrix(ytrue, pred, labels=[0, 1]).ravel()
    recall, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=np.mean(pred == ytrue),
        balanced=(recall + spec) / 2,
        precision=tp / max(tp + fp, 1),
        sensitivity=recall,
        specificity=spec,
        f1=2 * tp / (2 * tp + fn + fp),
        auc=roc_auc_score(ytrue, score),
    )


def split_3way(seed, partition, stratified=True):
    a, b, c = partition
    assert a + b + c == 100 and min(partition) > 0

    def split(i, size):
        return train_test_split(
            i, test_size=size, stratify=y[i] if stratified else None, random_state=seed
        )

    pool, test = split(np.arange(len(y)), c / 100)
    train, val = split(pool, b / (a + b))
    return train, val, test


def objective(w, x, t, h, activation="logistic"):
    """Flat weights including biases. Return mean CE, analytic gradient and malignant probability."""
    W = w[: 31 * h].reshape(31, h)
    V = w[31 * h :].reshape(h + 1, 2)
    z = x @ W[:-1] + W[-1]
    a = expit(z) if activation == "logistic" else np.tanh(z)
    logp = log_softmax(a @ V[:-1] + V[-1], axis=1)
    p = np.exp(logp)
    error = (p - np.eye(2)[t]) / len(x)
    delta = (error @ V[:-1].T) * (
        a * (1 - a) if activation == "logistic" else 1 - a * a
    )
    grad = np.r_[
        (x.T @ delta).ravel(), delta.sum(0), (a.T @ error).ravel(), error.sum(0)
    ]
    return -logp[np.arange(len(t)), t].mean(), grad, p[:, 1]


def scg(train, val, h, seed, activation="logistic"):
    """Moller-style SCG with finite-difference curvature and adaptive damping."""
    scaler = MinMaxScaler((-1, 1)).fit(X[train])
    rng = np.random.default_rng(seed)
    w = np.concatenate(
        [
            rng.uniform(-np.sqrt(6 / (i + j)), np.sqrt(6 / (i + j)), (i + 1) * j)
            for i, j in [(30, h), (h, 2)]
        ]
    )

    def loss(w, i):
        return objective(w, scaler.transform(X[i]), y[i], h, activation)

    f, g, _ = loss(w, train)
    d = -g
    damping = 1e-6
    best = np.inf
    history = []
    for epoch in range(250):
        if g @ d >= 0:
            d = -g
        norm = d @ d
        if norm < 1e-20:
            break
        sigma = 1e-5 / np.sqrt(norm)
        curvature = d @ (loss(w + sigma * d, train)[1] - g) / sigma
        delta = curvature + damping * norm
        if delta <= 0:
            damping -= 2 * curvature / norm
            delta = damping * norm + curvature
        step = -(g @ d) / delta
        candidate = w + step * d
        new, grad, _ = loss(candidate, train)
        ratio = 2 * (new - f) / (step * (g @ d))
        if ratio >= 0:
            beta = grad @ (grad - g) / (-g @ d)
            w, f, g, d = candidate, new, grad, -grad + beta * d
        damping = np.clip(
            damping * (4 if ratio < 0.25 else 0.5 if ratio > 0.75 else 1), 1e-15, 1e15
        )
        if ratio < 0:
            continue
        epoch = len(history)
        v = loss(w, val)[0]
        history.append((f, v, np.linalg.norm(g)))
        if v < best:
            best, saved, index = v, w.copy(), epoch
        if epoch - index >= 6:
            break
    return (
        lambda i: loss(saved, i)[2],
        pd.DataFrame(history, columns=["train", "validation", "gradient"]),
        index + 1,
    )


def train_ann(Xtr, ytr, Xva, yva, n_hidden, seed):
    """Replay Adam and restore the lowest validation loss."""
    scaler = MinMaxScaler((-1, 1)).fit(Xtr)
    Xtr_, Xva_ = scaler.transform(Xtr), scaler.transform(Xva)
    model = MLPClassifier(
        hidden_layer_sizes=(n_hidden,),
        activation="logistic",
        solver="adam",
        learning_rate_init=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        alpha=1e-4,
        random_state=seed,
    )
    classes, rng = np.array([0, 1]), np.random.RandomState(seed)
    best_loss, best_model, best_epoch, wait = np.inf, None, 0, 0
    hist = {"train": [], "val": []}
    for epoch in range(MAX_EPOCHS):
        idx = rng.permutation(len(Xtr_))
        model.partial_fit(Xtr_[idx], ytr[idx], classes=classes)
        hist["train"].append(log_loss(ytr, model.predict_proba(Xtr_), labels=classes))
        hist["val"].append(log_loss(yva, model.predict_proba(Xva_), labels=classes))
        if hist["val"][-1] < best_loss - 1e-6:
            best_loss, best_model, best_epoch, wait = (
                hist["val"][-1],
                copy.deepcopy(model),
                epoch,
                0,
            )
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return best_model, scaler, hist, best_epoch
