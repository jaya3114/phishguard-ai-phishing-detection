import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def test_app_renders_and_scans_a_url(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()

        self.assertEqual(len(app.exception), 0)
        app.text_input(key="single_url").set_value("https://example.com")
        app.button(key="scan_url").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["single_result"]["url"], "https://example.com")


if __name__ == "__main__":
    unittest.main()
