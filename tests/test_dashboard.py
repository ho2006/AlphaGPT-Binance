import importlib.util
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install requirements-optional.txt for dashboard tests")
class DashboardTests(unittest.TestCase):
    def test_futures_dashboard_renders(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=15).run()
        app.radio(key="workspace").set_value("历史回测").run()
        app.radio[1].set_value("U 本位合约").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)

    def test_all_saved_report_schemas_render(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        reports = list((root / "research").glob("*/report.json"))
        app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=15).run()
        app.radio(key="workspace").set_value("历史回测").run()
        self.assertEqual(len(app.exception), 0)
        for report in reports:
            with self.subTest(experiment=report.parent.name):
                app.selectbox[0].set_value(report.parent.name).run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.metric), 4)
                self.assertEqual(len(app.tabs), 4)

    def test_workbench_and_orderflow_results(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("启动 CUDA 训练", [button.label for button in app.button])
        self.assertIn("更新数据", [button.label for button in app.button])
        rows = [(symbol, date(2026, 9, 1), date(2026, 9, 3), 3, 100) for symbol in ("BTCUSDT", "ETHUSDT", "BNBUSDT")]
        with patch("dashboard.workbench.flow_inventory", return_value=(rows, None)):
            app.run()
            self.assertEqual(app.metric[2].value, "3 天")
        app.radio(key="train_family").set_value("合约因子搜索").run()
        self.assertEqual(len(app.exception), 0)
        app.radio(key="data_mode").set_value("合约新快照").run()
        self.assertEqual(len(app.exception), 0)
        app.radio(key="workspace").set_value("订单流研究").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)


if __name__ == "__main__":
    unittest.main()
