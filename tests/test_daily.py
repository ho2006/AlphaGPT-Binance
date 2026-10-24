import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from model_core.backtest import backtest
from model_core.config import FEATURE_NAMES, INTERVAL_MS
from model_core.daily import choose_features, daily_population, fit_checkpoints, pack_days, run, training_folds
from model_core.data_loader import validate_rows
from model_core.factors import compute_daily_features
from test_binance import sample_rows


class DailyFeatureTests(unittest.TestCase):
    def test_features_are_causal_and_duplicate_is_removed(self):
        frame = validate_rows(sample_rows(), "BTCUSDT", 1201 * INTERVAL_MS)
        full = compute_daily_features(frame)
        prefix = compute_daily_features(frame.iloc[:700])
        np.testing.assert_allclose(prefix.to_numpy(), full.iloc[:700].to_numpy(), equal_nan=True)
        self.assertEqual(len(full.columns), 17)
        self.assertEqual(tuple(full.columns[:10]), FEATURE_NAMES)
        data = SimpleNamespace(features=np.stack([full.fillna(0).to_numpy()] * 3, axis=1), feature_names=tuple(full.columns))
        self.assertNotIn("reversal_1d", choose_features(data, "dedup", 600))
        altered = copy.deepcopy(data)
        altered.features[600:] *= 100
        self.assertEqual(choose_features(data, "compact", 600), choose_features(altered, "compact", 600))

    def test_volume_reference_uses_only_past_matching_utc_slots(self):
        frame = validate_rows(sample_rows(), "BTCUSDT", 1201 * INTERVAL_MS)
        frame["quote_volume"] = np.arange(len(frame)) + 100.0
        features = compute_daily_features(frame)
        t = 250
        expected = np.log(frame["quote_volume"].iloc[t] / frame["quote_volume"].iloc[[t - 6 * day for day in range(1, 31)]].mean())
        self.assertAlmostEqual(features["relative_volume_4h"].iloc[t], expected)

    def test_training_labels_end_before_validation_decision(self):
        dates = pd.date_range("2021-01-31 04:00", "2026-10-22", freq="4h", tz="UTC")
        folds = training_folds(dates)
        self.assertEqual(len(folds), 6)
        self.assertEqual(dates[folds[0][0]].hour, 0)
        self.assertLessEqual(dates[folds[-1][1] - 1] + pd.Timedelta(hours=8), pd.Timestamp("2024-01-01", tz="UTC"))

    def test_cuda_is_required(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(Path("unused"), Path("unused"))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DailyCudaTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator(device="cuda").manual_seed(17)
        self.design = torch.randn(90, 3, 4, dtype=torch.float64, device="cuda", generator=generator)
        self.design[..., -1] = 1
        self.returns = torch.randn(90, 3, dtype=torch.float64, device="cuda", generator=generator) * 0.01

    def test_daily_packing_preserves_four_hour_net_pnl(self):
        folds = [(0, 37), (37, 88)]
        design, returns, durations = pack_days(self.design, self.returns, folds, phases=(0,))
        weight = self.design.new_tensor([0.3, -0.2, 0.4, 0.1])
        for index, (a, b) in enumerate(folds):
            daily = backtest(design[index] @ weight, returns[index], hold=1)
            bars = backtest(self.design[a:b] @ weight, self.returns[a:b], hold=6)
            torch.testing.assert_close(daily["net_return"], bars["net_return"])
            self.assertAlmostEqual(durations[index].item(), (b - a) / 6)

    def test_population_fees_and_activity_match_individual_backtest(self):
        design, returns, durations = pack_days(self.design, self.returns, [(0, 89)], phases=(0,))
        weights = self.design.new_tensor([[0.3, -0.2, 0.4, 0.1], [0, 0, 0, -1]])
        scores, rates = daily_population(design, returns, durations, weights, activity_weight=0, phases=1)
        for i, weight in enumerate(weights):
            outcome = backtest(design[0] @ weight, returns[0], hold=1)
            expected_rate = (outcome["one_way_trades"] - outcome["position"][-1].sum()) / durations[0]
            torch.testing.assert_close(scores[i], 2 * outcome["fitness"])
            torch.testing.assert_close(rates[i], expected_rate)
        self.assertEqual(rates[1].item(), 0)

    def test_training_is_reproducible_and_ignores_future(self):
        changed = self.design.clone()
        changed_returns = self.returns.clone()
        changed[60:] *= 100
        changed_returns[60:] = -0.9
        args = ([(0, 59)], 11, (2, 4), 32, 1.0, lambda *args: None)
        first = list(fit_checkpoints(self.design, self.returns, *args))
        second = list(fit_checkpoints(changed, changed_returns, *args))
        self.assertEqual([row[0] for row in first], [2, 4])
        for original, altered in zip(first, second):
            torch.testing.assert_close(original[1], altered[1])
            self.assertEqual(original[2:], altered[2:])


if __name__ == "__main__":
    unittest.main()
