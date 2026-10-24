import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data_pipeline.fetcher import fetch_klines
from model_core.backtest import backtest
from model_core.config import FEATURE_NAMES, INTERVAL_MS, SYMBOLS
from model_core.data_loader import load_data, validate_rows
from model_core.engine import build_candidates, fit_ridge, run
from model_core.factors import compute_features


def sample_rows(count=1200):
    rows = []
    for i in range(count):
        price = 100 + i * 0.01 + np.sin(i / 7)
        rows.append([i * INTERVAL_MS, price, price + 2, price - 2, price + 0.1, 10 + i % 5, (i + 1) * INTERVAL_MS - 1, 1000, 20, 5, 500, 0])
    return rows


class DataTests(unittest.TestCase):
    def test_features_are_causal(self):
        frame = validate_rows(sample_rows(), "BTCUSDT", 1201 * INTERVAL_MS)
        prefix = compute_features(frame.iloc[:500])
        full = compute_features(frame)
        np.testing.assert_allclose(prefix.to_numpy(), full.iloc[:500].to_numpy(), equal_nan=True)
        self.assertEqual(tuple(full.columns), FEATURE_NAMES)

    def test_reject_duplicate_gap_and_unclosed_candles(self):
        for rows in (sample_rows(3) + sample_rows(1), sample_rows(4)[::2]):
            with self.assertRaises(ValueError):
                validate_rows(rows, "BTCUSDT", 5 * INTERVAL_MS)
        with self.assertRaises(ValueError):
            validate_rows(sample_rows(3), "BTCUSDT", 2 * INTERVAL_MS)

    def test_reject_invalid_ohlc(self):
        rows = sample_rows(3)
        rows[1][2] = 1
        with self.assertRaises(ValueError):
            validate_rows(rows, "BTCUSDT", 4 * INTERVAL_MS)

    def test_shortened_closed_candle_and_timestamp_bounds(self):
        rows = sample_rows(3)
        rows[-1][6] = rows[-1][0] + 1
        self.assertEqual(len(validate_rows(rows, "BTCUSDT", 3 * INTERVAL_MS)), 3)
        with self.assertRaises(ValueError):
            validate_rows(rows, "BTCUSDT", rows[-1][6] + 1)
        for timestamp in (rows[-1][0] - 1, rows[-1][0] + INTERVAL_MS):
            rows[-1][6] = timestamp
            with self.assertRaises(ValueError):
                validate_rows(rows, "BTCUSDT", 3 * INTERVAL_MS)

    def test_loader_next_open_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = sample_rows()
            for symbol in SYMBOLS:
                (path / f"{symbol}_4h.json").write_text(json.dumps(rows))
            data = load_data(path)
        i = data.indices[0]
        expected = rows[i + 2][1] / rows[i + 1][1] - 1
        np.testing.assert_allclose(data.returns[0], [expected] * 3)
        np.testing.assert_allclose(data.closes[0], [rows[i][4]] * 3)
        self.assertEqual(len(data.features), 1018)
        self.assertEqual(len(data.hashes), 3)

    def test_pagination_and_no_partial_history(self):
        calls = []
        def request(path, params):
            calls.append(params["startTime"])
            return sample_rows(4)[len(calls) * 2 - 2:len(calls) * 2]
        with patch("data_pipeline.fetcher.time.sleep"):
            result = fetch_klines("BTCUSDT", 0, 4 * INTERVAL_MS, request)
        self.assertEqual(calls, [0, 2 * INTERVAL_MS])
        self.assertEqual(len(result), 4)
        with self.assertRaises(ValueError):
            fetch_klines("BTCUSDT", 0, 4 * INTERVAL_MS, lambda *args: [])


class BacktestTests(unittest.TestCase):
    def test_entry_and_liquidation_fees(self):
        result = backtest(torch.ones(1, 1), torch.tensor([[0.1]], dtype=torch.float64), hold=1, cost=0.01)
        self.assertAlmostEqual(result["net_return"].item(), 1.1 * 0.99 ** 2 - 1)
        self.assertEqual(result["one_way_trades"].item(), 2)

    def test_cash_has_zero_pnl_and_cost(self):
        result = backtest(torch.zeros(12, 3), torch.full((12, 3), -0.1))
        self.assertEqual(result["net_return"].item(), 0)
        self.assertEqual(result["one_way_trades"].item(), 0)

    def test_held_position_and_no_rebalancing_fees(self):
        prediction = torch.tensor([[1.0], [-1.0], [-1.0], [-1.0]])
        result = backtest(prediction, torch.zeros_like(prediction), hold=2, cost=0.01)
        torch.testing.assert_close(result["position"].flatten(), torch.tensor([1., 1., 0., 0.], dtype=torch.float64))
        self.assertAlmostEqual(result["net_return"].item(), 0.99 ** 2 - 1)

    def test_asset_sleeves_and_drawdown(self):
        result = backtest(torch.ones(2, 2), torch.tensor([[0.1, -0.1], [-0.2, 0.0]], dtype=torch.float64), cost=0)
        self.assertAlmostEqual(result["net_return"].item(), (1.1 * 0.8 + 0.9) / 2 - 1)
        self.assertAlmostEqual(result["max_drawdown"].item(), 0.11)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            backtest(torch.ones(3, 1), torch.full((3, 1), float("nan")))
        with self.assertRaises(ValueError):
            backtest(torch.ones(3, 1), torch.zeros(3, 1), cost=-0.01)


class CudaTests(unittest.TestCase):
    def test_no_cpu_training_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            fit_ridge(torch.ones(3, 2), torch.ones(3), 0.1)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(Path("unused"), Path("unused"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fit_matches_cpu_reference(self):
        torch.manual_seed(42)
        x = torch.randn(100, 4, dtype=torch.float64, device="cuda")
        x[:, -1] = 1
        y = x @ torch.tensor([0.1, -0.2, 0.5, 1.0], dtype=torch.float64, device="cuda")
        actual = fit_ridge(x, y, 0.01)
        cx, cy = x.cpu(), y.cpu()
        penalty = torch.eye(4, dtype=torch.float64) * 0.01
        penalty[-1, -1] = 0
        expected = torch.linalg.solve(cx.T @ cx / 100 + penalty, cx.T @ cy / 100)
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-10, rtol=1e-8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_future_changes_do_not_change_training(self):
        rng = np.random.default_rng(42)
        data = SimpleNamespace(features=rng.normal(size=(600, 3, 10)), indices=np.arange(600), opens=np.exp(rng.normal(0, 0.001, (700, 3)).cumsum(axis=0)) * 100)
        changed = copy.deepcopy(data)
        changed.features[300:] *= 100
        changed.opens[300:] *= 100
        original, mean, std = build_candidates(data, 300)
        altered, new_mean, new_std = build_candidates(changed, 300)
        self.assertEqual(len(original), 42)
        torch.testing.assert_close(mean, new_mean)
        torch.testing.assert_close(std, new_std)
        for before, after in zip(original, altered):
            self.assertEqual(before["parameters"], after["parameters"])
            torch.testing.assert_close(before["prediction"][:300], after["prediction"][:300])


if __name__ == "__main__":
    unittest.main()
