import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from research import (
    X,
    y,
    table,
    examples,
    model,
    parse,
    predict,
    features,
    contributions,
    design,
)


class StudyTests(unittest.TestCase):
    def test_results(self):
        self.assertEqual(X.shape, (569, 30))
        self.assertEqual(np.bincount(y).tolist(), [357, 212])
        self.assertEqual(len(table("search")), 920)
        c = table("comparison")
        outer = c[c.protocol == "B folds"].set_index("model").sort_index()
        self.assertEqual(len(outer), 53)
        for protocol, file in [
            ("A repeats", "runs"),
            ("A folds", "cv"),
            ("B folds", "scores"),
        ]:
            ref = c[c.protocol == protocol].set_index("model").sort_index()
            g = table(file).groupby("model")
            rates = [
                "accuracy",
                "precision",
                "sensitivity",
                "specificity",
                "auc",
                "balanced",
                "f1",
            ]
            np.testing.assert_allclose(ref[rates], g[rates].mean())
            for key in ["tp", "fp", "tn", "fn", "seconds"]:
                np.testing.assert_allclose(ref[key], g[key].sum())
            np.testing.assert_allclose(ref.sd, g.accuracy.std())
        for name, totals in [
            ("Stack", [206, 353, 4, 6]),
            ("Tuned ANN", [204, 352, 5, 8]),
        ]:
            self.assertEqual(outer.loc[name, ["tp", "tn", "fp", "fn"]].tolist(), totals)
        self.assertEqual(
            table("published_3").iloc[-1, 1:4].tolist(), [98.5, 98.3, 98.8]
        )
        self.assertEqual(table("published_7").test.iloc[-1], 98.7)

    def test_saved(self):
        d = examples()
        np.testing.assert_array_equal(d.target, y)
        for k, (train, test) in enumerate(design.folds):
            pipe = model(k)
            np.testing.assert_allclose(
                pipe.predict_proba(X.to_numpy()[test])[:, 1],
                d.score.iloc[test],
                atol=1e-12,
            )
            np.testing.assert_array_equal(
                pipe.predict(X.to_numpy()[test]), d.prediction.iloc[test]
            )
            self.assertTrue(np.isfinite(contributions(X.iloc[test[0]], k)).all())

    def test_deployment(self):
        frame = parse(X.iloc[:3].to_csv(index=False).encode())
        np.testing.assert_allclose(
            predict(frame)["Malignant score"],
            model().predict_proba(X.to_numpy()[:3])[:, 1],
        )
        np.testing.assert_allclose(model()[0].center_, X.median())
        self.assertLess(model()[-1].n_iter_, model()[-1].max_iter)
        self.assertIs(model(), model())

    def test_invalid(self):
        good = X.iloc[:1].to_csv(index=False)
        for raw in [
            "",
            good.splitlines()[0],
            good.replace("mean_radius", "id"),
            good.replace("mean_radius", "mean_area"),
            X.iloc[:1, ::-1].to_csv(index=False),
            good + ",",
            good.replace("17.99", "inf"),
            good.replace("17.99", "NaN"),
            good.replace("17.99", ""),
            good.replace("17.99", "text"),
        ]:
            with self.subTest(raw=raw[:20]), self.assertRaises(ValueError):
                parse(raw.encode())


if __name__ == "__main__":
    unittest.main()
