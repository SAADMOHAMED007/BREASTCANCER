"""Optional browser smoke test against the running app."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="msedge", headless=True)
    p = browser.new_page(viewport={"width": 1440, "height": 940})
    p.set_default_timeout(8000)
    p.goto(os.getenv("APP_URL", "http://127.0.0.1:8501"))

    def click(t):
        p.get_by_text(t, exact=True).first.click()
        p.wait_for_timeout(950)

    def check(t):
        p.get_by_text(t, exact=False).first.wait_for(state="attached")
        assert not p.locator("[data-testid=stException]").count()

    def download(t):
        with p.expect_download() as info:
            click(t)
        raw = info.value.path().read_bytes()
        assert len(raw) > 50
        return raw

    try:
        check("held-out predictions")
        p.wait_for_timeout(500)
        if os.getenv("SCREENSHOT"):
            p.screenshot(path=str(Path(os.environ["TEMP"]) / "neuro.png"))
        for page, term in [
            ("Dataset Exploration", "WDBC records"),
            ("ANN Architecture", "Recorded learning"),
            ("Taguchi Optimization", "Confirmation"),
            ("Model Performance", "All outer"),
            ("Prediction Center", "Misclassified"),
            ("Explainable AI", "Individual explanation"),
            ("Research Comparison", "Our Scientific"),
            ("About the Project", "Project credits"),
        ]:
            p.wait_for_timeout(700)
            click(page)
            check(term)
            if page not in ["About the Project", "Prediction Center"]:
                p.locator(".js-plotly-plot .main-svg").first.wait_for(state="attached")
            p.wait_for_timeout(600)
            print(page, p.locator(".js-plotly-plot").count(), flush=True)
            if page == "Dataset Exploration":
                for tab in ["Scatterplot", "Correlations", "Statistics"]:
                    click(tab)
            if page == "ANN Architecture":
                p.locator("[data-testid=stSelectbox]").first.click()
                click("Optimized ANN")
                check("All selected")
                if os.getenv("SCREENSHOT"):
                    p.screenshot(path=str(Path(os.environ["TEMP"]) / "arch.png"))
            if page == "Model Performance":
                for tab in [
                    "ROC and precision–recall",
                    "Fold distribution",
                    "Cost and comparison",
                ]:
                    click(tab)
                download("Download comparison CSV")
            if page == "Prediction Center":
                click("Misclassified")
                click("Predict")
                check("Predicted class")
                p.locator(".js-plotly-plot .main-svg").first.wait_for(state="attached")
                assert "Recorded diagnosis" not in p.locator("body").inner_text()
                click("Reveal Actual Diagnosis")
                check("Recorded diagnosis")
                click("Manual input")
                click("Load example · WDBC row 0")
                click("Predict")
                check("Predicted class")
                click("CSV upload")
                raw = download("Download CSV template")
                for payload in [b"bad\n1\n", raw + raw.splitlines(keepends=True)[1]]:
                    p.locator("input[type=file]").set_input_files(
                        dict(name="demo.csv", mimeType="text/csv", buffer=payload)
                    )
                    p.wait_for_timeout(700)
                    if payload.startswith(b"bad"):
                        check("Check your measurements")
                    else:
                        click("Predict")
                        assert len(download("Download predictions").splitlines()) == 3
            if page == "About the Project":
                assert download("Download scientific report").startswith(b"%PDF")
                download("Download team.json")
        click("Home")
        check("held-out predictions")
        print("Browser checks passed")
    except Exception:
        print(p.locator("body").inner_text()[-1400:])
        raise
    finally:
        browser.close()
