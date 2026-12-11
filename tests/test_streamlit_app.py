import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def create_app(self):
        self.enterContext(patch("src.database.record_scan"))
        self.enterContext(
            patch(
                "src.database.get_recent_scans",
                return_value={
                    "history": [
                        {
                            "id": 1,
                            "url": "https://example.com",
                            "verdict": "Legitimate",
                            "is_phishing": False,
                            "risk_score": 0.0,
                            "risk_level": "Low",
                            "active_model": "Ensemble (Random Forest + XGBoost)",
                            "scanned_at": "2026-12-11 08:00:00 UTC",
                        }
                    ],
                    "stats": {
                        "total_scans": 1,
                        "phishing_count": 0,
                        "legitimate_count": 1,
                    },
                },
            )
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        return AppTest.from_file(str(app_path), default_timeout=30).run()

    def test_app_renders_and_scans_a_url(self):
        app = self.create_app()

        self.assertEqual(len(app.exception), 0)
        app.text_input(key="single_url").set_value("https://example.com")
        app.button(key="scan_url").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["single_result"]["url"], "https://example.com")
        app.radio(key="dashboard_section").set_value("History").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.main.get("vega_lite_chart")), 1)

    def test_bulk_scan_renders_risk_chart(self):
        app = self.create_app()
        app.radio(key="dashboard_section").set_value("Bulk Scan").run()
        app.text_area(key="bulk_urls").set_value(
            "https://example.com\nhttps://example.org/login"
        )
        app.button(key="bulk_scan").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state["bulk_results"]), 2)
        self.assertEqual(len(app.main.get("vega_lite_chart")), 1)

    def test_bulk_csv_upload_runs_real_predictions(self):
        app = self.create_app()
        app.radio(key="dashboard_section").set_value("Bulk Scan").run()
        app.radio(key="bulk_input_method").set_value("Upload CSV").run()
        app.file_uploader[0].set_value(
            ("urls.csv", b"URL\nhttps://example.com\n", "text/csv")
        ).run()
        app.button(key="bulk_scan").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state["bulk_results"]), 1)
        self.assertIn("Phishing risk (%)", app.session_state["bulk_results"][0])

    def test_model_performance_page_renders_validation_data(self):
        app = self.create_app()
        app.radio(key="dashboard_section").set_value("Model Performance").run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.main.get("vega_lite_chart")), 1)
        self.assertEqual(len(app.main.image), 3)
        self.assertEqual(len(app.main.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
