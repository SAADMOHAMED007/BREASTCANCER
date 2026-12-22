"""Regression check for the Home headline, not just the surrounding prose."""
import sys
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

class OverviewTests(unittest.TestCase):
    def test_home_headline_uses_smoothed_results(self):
        app = AppTest.from_file(str(APP / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        html = [str(element.value) for element in app.get("html")]
        self.assertTrue(any("<span>Best CV · Smoothed Stacking</span><strong>98.77%</strong>" in element for element in html))
        self.assertFalse(any("<span>Best overall · Stack</span><strong>98.24%</strong>" in element for element in html))
        self.assertTrue(any("Smoothed Stacking · held-out predictions" in element for element in html))
        self.assertTrue(any("562 correct decisions" in cap.value for cap in app.caption))

    def test_navigation_and_research_comparison(self):
        app = AppTest.from_file(str(APP / "app.py"), default_timeout=30).run()
        for name in ("Dataset Exploration", "ANN Architecture", "Taguchi Optimization",
                     "Model Performance", "Prediction Center", "Explainable AI",
                     "Research Comparison", "About the Project"):
            next(b for b in app.button if b.label == name).click().run()
            self.assertFalse(app.exception, name)
            elements = [*app.get("html"), *app.markdown, *app.caption, *app.info]
            values = [str(element.value) for element in elements]
            if name in ("Model Performance", "Research Comparison"):
                self.assertTrue(any("98.77%" in v for v in values), name)
            if name == "Research Comparison":
                self.assertTrue(any("McNemar p=0.250" in v for v in values), name)
            if name == "Prediction Center":
                self.assertTrue(any("not the 98.77% Smoothed Stacking" in v for v in values), name)


if __name__ == "__main__":
    unittest.main()
