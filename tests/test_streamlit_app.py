import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class SalaryStreamlitAppTests(unittest.TestCase):
    def test_app_renders_and_completes_prediction(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input), 1)
        self.assertEqual(len(app.button), 1)

        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 1)
        self.assertIn("Predicted salary", app.metric[0].label.lower())


if __name__ == "__main__":
    unittest.main()
