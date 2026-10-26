import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("nautilus_trader"), "Install requirements-execution.txt")
class NautilusExecutionTests(unittest.TestCase):
    def test_testnet_only_futures_configuration(self):
        from execution.nautilus import testnet_config

        config = testnet_config()
        client = config.exec_clients["BINANCE"]
        self.assertEqual(client.environment.value, "TESTNET")
        self.assertEqual(client.account_type.value, "USDT_FUTURES")
        self.assertTrue(client.use_reduce_only)
        self.assertIsNone(client.api_key)

    def test_real_engine_reversal_funding_and_flat_exit(self):
        from execution.nautilus import replay
        from model_core.config import ROOT
        from model_core.futures import load_futures

        directory = ROOT / "data" / "binance_usdm"
        if not directory.exists():
            self.skipTest("Futures snapshot required")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dates = pd.date_range("2026-01-01 04:00", periods=4, freq="4h", tz="UTC")
            targets = pd.DataFrame({"execution_time": dates, "BTCUSDT_quantity": [0.01, -0.01, -0.01, 0], "ETHUSDT_quantity": [0] * 4, "BNBUSDT_quantity": [0] * 4})
            targets.to_csv(root / "targets.csv", index=False)
            result = replay(directory, root / "targets.csv", root / "result")
            self.assertEqual(result["fills"], 4)
            self.assertEqual(result["failures"], [])
            self.assertEqual(result["open_positions"], 0)
            data, arrays = load_futures(directory)
            rows = (data.dates + pd.Timedelta(hours=4)).get_indexer(dates)
            quantity = targets.BTCUSDT_quantity.to_numpy()
            expected = 10000 + sum(quantity * (arrays[1][rows, 0] - arrays[0][rows, 0] - arrays[2][rows, 0]))
            expected -= sum(abs(quantity - pd.Series(quantity).shift(1, fill_value=0).to_numpy()) * arrays[0][rows, 0] * 0.0007)
            self.assertAlmostEqual(result["final_balance"], expected, delta=0.02)
            from execution.audit import audit

            audited = audit(directory, root / "result", root / "targets.csv")
            self.assertEqual(audited["complete_round_trips"], 2)
            self.assertTrue(audited["balance_reconciled"])
            self.assertAlmostEqual(audited["net_return"], result["net_return"], places=6)


if __name__ == "__main__":
    unittest.main()
