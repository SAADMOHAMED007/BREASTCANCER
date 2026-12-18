from core import *
from itertools import combinations
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
    RFE,
    SelectFromModel,
)
from sklearn.decomposition import PCA
from functools import partial

levels = dict(
    width=[10, 15, 20],
    activation=["logistic", "tanh", "relu"],
    alpha=[0.001, 0.1, 1.0],
    scale=["standard", "range", "robust"],
)
oa = np.array(
    [[i, j, (i + j) % 3, (i + 2 * j) % 3] for i in range(3) for j in range(3)]
)
assert oa.shape == (9, 4)
for a, b in combinations(oa.T, 2):
    assert np.array_equal(np.bincount(3 * a + b), np.ones(9))


def snr(scores):
    z = np.asarray(scores, dtype=float) * 100
    return -10 * np.log10(np.mean(z**-2)) if z.min() > 0 else -np.inf


class Correlation(TransformerMixin, BaseEstimator):
    """Greedy redundancy reduction with absolute point-biserial relevance."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        corr = np.abs(np.corrcoef(np.column_stack([X, y]).T))
        self.indices_ = []
        for _ in range(self.k):
            gain = corr[:-1, -1].copy()
            if self.indices_:
                gain *= 1 - corr[:-1, self.indices_].max(1)
                gain[self.indices_] = -np.inf
            self.indices_.append(int(gain.argmax()))
        return self

    def transform(self, X):
        return X[:, self.indices_]


def selectors(k):
    return {
        "Correlation": Correlation(k),
        "MI": SelectKBest(partial(mutual_info_classif, random_state=0), k=k),
        "ANOVA": SelectKBest(f_classif, k=k),
        "RFE": RFE(LogisticRegression(), n_features_to_select=k, step=3),
        "L1": SelectFromModel(
            LogisticRegression(solver="liblinear", penalty="l1", C=2, random_state=0),
            threshold=-np.inf,
            max_features=k,
        ),
        "PCA": PCA(k, svd_solver="full"),
    }


from sklearn.preprocessing import RobustScaler


def ann(
    width=15,
    activation="logistic",
    alpha=0.1,
    scale="standard",
    depth=1,
    selected=False,
    solver="lbfgs",
    rate=0.005,
    batch=64,
    patience=10,
):
    layers = (width,) if depth == 1 else (width, 6)
    steps = [
        {
            "standard": StandardScaler(),
            "range": MinMaxScaler((-1, 1)),
            "robust": RobustScaler(),
        }[scale]
    ]
    if selected:
        steps.append(SelectKBest(k=15))
    steps.append(
        MLPClassifier(
            layers,
            activation=activation,
            alpha=alpha,
            solver=solver,
            random_state=0,
            max_iter=350,
            learning_rate_init=rate,
            batch_size=batch,
            n_iter_no_change=patience,
        )
    )
    return make_pipeline(*steps)


from sklearn.base import ClassifierMixin


class Stopped(ClassifierMixin, BaseEstimator):
    """Isolate the stopping sample before fitting even the input scaler."""

    def __init__(self, params):
        self.params = params

    def fit(self, X, y):
        tr, v = train_test_split(
            np.arange(len(y)), test_size=0.15, random_state=0, stratify=y
        )
        self.classes_ = np.array([0, 1])
        pipe = ann(**self.params)
        scaler, net = pipe.steps[0][1], pipe[-1]
        z = scaler.fit_transform(X[tr])
        zv = scaler.transform(X[v])
        best = np.inf
        for e in range(150):
            net.partial_fit(z, y[tr], classes=self.classes_)
            loss = log_loss(y[v], net.predict_proba(zv))
            if loss < best - 1e-6:
                best, last, self.model_ = loss, e, copy.deepcopy(pipe)
            if e - last >= self.params["patience"]:
                break
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)
