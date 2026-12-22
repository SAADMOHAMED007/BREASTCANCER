"""Read-only interface to the study and trusted, local estimators."""

import csv
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
import design
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = APP / "artifacts"
TABLES = ROOT / "results/tables"
EXPERIMENTS = ROOT / "results/experiments"
features = design.features
X = pd.DataFrame(design.X, columns=features)
y = design.y
classes = ["Benign", "Malignant"]
if list(pd.read_csv(TABLES / "description.csv").iloc[:, 0]) != features:
    raise ValueError("Study feature order mismatch")


@st.cache_data(show_spinner=False)
def _read_table(name, modified_ns, size):
    return pd.read_csv(TABLES / (name + ".csv"))


def table(name):
    # Invalidate the cached CSV after a results refresh, even in a live session.
    stat = (TABLES / (name + ".csv")).stat()
    return _read_table(name, stat.st_mtime_ns, stat.st_size)


def choices(k):
    return json.loads((EXPERIMENTS / f"fold{k}/choice.json").read_text())


@st.cache_resource(show_spinner=False)
def model(k=None):
    if k is None:
        meta = json.loads((ART / "metadata.json").read_text())
        if meta["features"] != features or meta["classes"] != classes:
            raise ValueError("Deployment schema mismatch")
        path = ART / "deployment.joblib"
    else:
        if k not in range(10):
            raise ValueError("Unknown fold")
        path = EXPERIMENTS / f"fold{int(k)}/ann.joblib"
    obj = joblib.load(path)
    pipe = getattr(obj, "model_", obj)
    if pipe.n_features_in_ != len(features) or list(pipe.classes_) != [0, 1]:
        raise ValueError("Unexpected model inputs or encoding")
    return pipe


def examples():
    return (
        table("predictions").query("model == 'Tuned ANN'").set_index("row").sort_index()
    )


def parse(raw):
    try:
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Use a valid UTF-8 comma-separated file") from exc
    if len(rows) < 2:
        raise ValueError("Include a header and at least one observation")
    if rows[0] != features:
        missing = sorted(set(features) - set(rows[0]))
        extra = sorted(set(rows[0]) - set(features))
        raise ValueError(
            f"Match template names and order exactly. Missing {missing}. Unexpected {extra}. Exclude IDs and labels"
        )
    for i, row in enumerate(rows[1:], 2):
        if len(row) != len(features):
            raise ValueError(f"Row {i} needs 30 fields")
    frame = pd.DataFrame(rows[1:], columns=features).apply(
        pd.to_numeric, errors="coerce"
    )
    bad = np.argwhere(~np.isfinite(frame.to_numpy(float)))
    if bad.size:
        i, j = bad[0]
        raise ValueError(f"Row {i+2}, {features[j]} requires a finite number")
    return frame.astype(float)


def predict(frame):
    if (
        list(frame) != features
        or frame.empty
        or not np.isfinite(frame.to_numpy(float)).all()
    ):
        raise ValueError("Supply all 30 ordered, finite measurements")
    net = model()
    a = frame.to_numpy(float)
    with np.errstate(over="raise", invalid="raise"):
        scores = net.predict_proba(a)[:, 1]
        labels = net.predict(a)
    if not np.isfinite(scores).all():
        raise ValueError("Numerical overflow. Review the input magnitudes")
    return pd.DataFrame(
        {
            "Row": np.arange(1, len(a) + 1),
            "Prediction": np.array(classes)[labels],
            "Malignant score": scores,
            "Outside range": ((frame < X.min()) | (frame > X.max()))
            .sum(axis=1)
            .to_numpy(),
        }
    )


def contributions(row, k=None):
    """One-at-a-time replacement by development medians, same fitted pipeline."""
    baseline = (X if k is None else X.iloc[design.folds[k][0]]).median()
    batch = np.tile(np.array(row, float), (len(features) + 1, 1))
    np.fill_diagonal(batch[1:], baseline.to_numpy())
    scores = model(k).predict_proba(batch)[:, 1]
    return pd.Series(scores[0] - scores[1:], index=features)
