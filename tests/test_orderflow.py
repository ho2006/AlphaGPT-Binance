import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data_pipeline.orderflow import COLUMNS, connect, day_ms, ingest_csv
from model_core.orderflow import FlowModel, flow_windows, normalized_inputs, run, split_indices


class OrderflowStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.database = self.root / "test.duckdb"
        self.con = connect(self.database)
        self.start = day_ms("2026-09-01")

    def tearDown(self):
        self.con.close()
        self.temp.cleanup()

    def csv(self, rows):
        path = self.root / "input.csv"
        path.write_text(",".join(COLUMNS) + "\n" + "\n".join(",".join(map(str, row)) for row in rows), encoding="utf-8")
        return path

    def rows(self):
        return [[10, 100, 2, 20, 20, self.start, "true"], [11, 110, 3, 21, 22, self.start + 1, "false"]]

    def test_persistence_direction_and_idempotence(self):
        path = self.csv(self.rows())
        self.assertTrue(ingest_csv(self.con, path, "BTCUSDT", "2026-09-01", "a" * 64, "fixture"))
        self.assertFalse(ingest_csv(self.con, path, "BTCUSDT", "2026-09-01", "a" * 64, "fixture"))
        self.con.close()
        self.con = connect(self.database)
        row = self.con.execute("SELECT open,close,signed_base,signed_quote,agg_count FROM flow_1m").fetchone()
        self.assertEqual(row, (100, 110, 1, 130, 2))
        self.assertEqual(self.con.execute("SELECT count(*) FROM agg_trades").fetchone()[0], 2)
        with self.assertRaisesRegex(ValueError, "revision"):
            ingest_csv(self.con, path, "BTCUSDT", "2026-09-01", "b" * 64, "fixture")

    def test_invalid_archive_rolls_back_all_tables(self):
        for change in (lambda rows: rows.append(rows[0]), lambda rows: rows[1].__setitem__(0, 12), lambda rows: rows[1].__setitem__(2, -1), lambda rows: rows[1].__setitem__(5, self.start * 1000)):
            rows = self.rows()
            change(rows)
            with self.assertRaises(ValueError):
                ingest_csv(self.con, self.csv(rows), "BTCUSDT", "2026-09-01", "a" * 64, "fixture")
            for table in ("imports", "agg_trades", "flow_1m"):
                self.assertEqual(self.con.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

    def test_day_seam_must_be_continuous(self):
        ingest_csv(self.con, self.csv(self.rows()), "BTCUSDT", "2026-09-01", "a" * 64, "fixture")
        row = [[20, 100, 2, 30, 30, self.start + 86400000, "true"]]
        with self.assertRaisesRegex(ValueError, "across"):
            ingest_csv(self.con, self.csv(row), "BTCUSDT", "2026-09-02", "b" * 64, "fixture")
        self.assertEqual(self.con.execute("SELECT count(*) FROM imports").fetchone()[0], 1)


class OrderflowModelTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"time_ms": np.arange(6) * 60000, "open": 100., "close": 101., "high": 102., "low": 99., "base_volume": 5., "quote_volume": 500., "signed_base": 1., "signed_quote": 100., "quote_square": 130000., "agg_count": 2})

    def test_windows_never_read_current_or_future_minute(self):
        frame = self.frame()
        expected = flow_windows(frame, np.array([180000]), 3)
        frame.loc[3:, "signed_quote"] = -500
        np.testing.assert_array_equal(expected, flow_windows(frame, np.array([180000]), 3))
        with self.assertRaisesRegex(ValueError, "Missing"):
            flow_windows(frame.drop(1), np.array([180000]), 3)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            flow_windows(frame, np.array([60000]), 3)

    def test_purge_training_labels_at_boundary(self):
        dates = pd.date_range("2026-09-01", periods=100, freq="4h", tz="UTC")
        a, b, train = split_indices(dates, "2026-09-08", "2026-09-12", 3)
        self.assertEqual((a, b), (42, 66))
        self.assertEqual(train[-1] + 3, a)

    def test_cuda_required(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(Path("unused"), Path("unused"), Path("unused"), "a", "b", "c", "d")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_shared_recursion_gradients_and_checkpoint(self):
        slow, flow = torch.randn(6, 3, device="cuda"), torch.randn(6, 5, 7, device="cuda")
        one, four = (FlowModel(3, 7, "recursive", cycles=k).cuda() for k in (1, 4))
        four.load_state_dict(one.state_dict())
        self.assertEqual(sum(p.numel() for p in one.parameters()), sum(p.numel() for p in four.parameters()))
        output = four(slow, flow)
        self.assertFalse(torch.allclose(one(slow, flow), output))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in four.parameters()))
        copy = FlowModel(3, 7, "recursive", cycles=4).cuda()
        copy.load_state_dict(four.state_dict())
        torch.testing.assert_close(copy(slow, flow), output)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_normalization_ignores_future(self):
        slow = np.arange(60, dtype=float).reshape(10, 3, 2)
        flow = np.arange(300, dtype=float).reshape(10, 3, 5, 2)
        expected, stats = normalized_inputs(slow, flow, 5)
        slow[5:] = 1e9
        flow[5:] = -1e9
        actual, other = normalized_inputs(slow, flow, 5)
        self.assertEqual(stats, other)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a[:5], b[:5])


if __name__ == "__main__":
    unittest.main()
