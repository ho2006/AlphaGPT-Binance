import importlib.util
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install requirements-optional.txt for dashboard tests")
class DashboardTests(unittest.TestCase):
    def test_futures_dashboard_renders(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=15).run()
        app.radio[0].set_value("U 本位合约").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)

    def test_all_saved_report_schemas_render(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        reports = list((root / "research").glob("*/report.json"))
        app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        for report in reports:
            with self.subTest(experiment=report.parent.name):
                app.selectbox[0].set_value(report.parent.name).run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.metric), 4)
                self.assertEqual(len(app.tabs), 4)


if __name__ == "__main__":
    unittest.main()
