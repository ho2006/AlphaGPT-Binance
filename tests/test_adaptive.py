import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from model_core.adaptive import online_predictions, policy_candidates, policy_diagnostics, population_fitness, risk_positions, rolling_predictions, run
from model_core.backtest import backtest


def sample_data(count=2400):
    rng = np.random.default_rng(42)
    opens = np.exp(rng.normal(0, 0.01, (count + 100, 3)).cumsum(axis=0)) * 100
    return SimpleNamespace(
        dates=pd.date_range("2023-01-01", periods=count, freq="4h", tz="UTC"),
        features=rng.normal(size=(count, 3, 10)),
        returns=opens[2:count + 2] / opens[1:count + 1] - 1,
        opens=opens,
        indices=np.arange(count),
    )


class AdaptiveTests(unittest.TestCase):
    def test_cuda_is_mandatory(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(Path("unused"), Path("unused"), "balanced")
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            online_predictions([], torch.ones(2, 2, 3), torch.ones(2, 3), 60, 1, 0.5)

    def test_trailing_stop_resets_at_new_entry_and_is_causal(self):
        closes = np.array([100, 110, 80, 90, 95, 100], dtype=float)[:, None, None]
        opens = np.array([100, 100, 109, 80, 90, 95], dtype=float)[:, None, None]
        scores = np.full_like(closes, 2.0)
        actual = risk_positions(scores, closes, opens, 1.0, 0.0, 0.1, 1)
        np.testing.assert_array_equal(actual[:, 0, 0], [True, True, False, True, True, True])
        prefix = risk_positions(scores[:4], closes[:4], opens[:4], 1.0, 0.0, 0.1, 1)
        np.testing.assert_array_equal(prefix, actual[:4])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AdaptiveCudaTests(unittest.TestCase):
    def test_population_matches_individual_backtests(self):
        generator = torch.Generator(device="cuda").manual_seed(17)
        prediction = torch.randn(60, 4, 3, dtype=torch.float64, device="cuda", generator=generator)
        returns = torch.randn(60, 3, dtype=torch.float64, device="cuda", generator=generator) * 0.01
        for hold in (1, 6, 18):
            actual = population_fitness(prediction, returns, hold)
            expected = torch.stack([backtest(prediction[:, i], returns, hold=hold)["fitness"] for i in range(4)])
            torch.testing.assert_close(actual, expected)

    def test_policy_training_ignores_future_features_and_returns(self):
        data = sample_data()
        cutoff = int(data.dates.searchsorted(pd.Timestamp("2024-01-01", tz="UTC")))
        altered = copy.deepcopy(data)
        altered.features[cutoff:] *= 100
        altered.returns[cutoff:] = -0.5
        config, prediction, _ = next(policy_candidates(data, balanced=True))
        other_config, other_prediction, _ = next(policy_candidates(altered, balanced=True))
        self.assertEqual(config, other_config)
        torch.testing.assert_close(prediction[:cutoff], other_prediction[:cutoff])

    def test_monthly_fit_embargo_and_future_isolation(self):
        data = sample_data(1500)
        cutoff = int(data.dates.searchsorted(pd.Timestamp("2023-07-01", tz="UTC")))
        altered = copy.deepcopy(data)
        altered.features[cutoff:] *= 20
        altered.opens[cutoff:] *= 2
        prediction, fits = rolling_predictions(data, 180, 24, 0.1)
        other_prediction, other_fits = rolling_predictions(altered, 180, 24, 0.1)
        torch.testing.assert_close(prediction[:cutoff], other_prediction[:cutoff])
        for before, after in zip(fits, other_fits):
            self.assertLess(pd.Timestamp(before["last_label_end"]), pd.Timestamp(before["first_signal"]))
            if pd.Timestamp(before["first_signal"]) <= data.dates[cutoff]:
                self.assertEqual(before, after)

    def test_online_selection_never_sees_future_pnl(self):
        data = sample_data(1500)
        cutoff = int(data.dates.searchsorted(pd.Timestamp("2023-07-01", tz="UTC")))
        returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
        positions = torch.tensor(data.features[..., :4] > 0, dtype=torch.float64, device="cuda").permute(0, 2, 1)
        prediction, fits = online_predictions(data.dates, positions, returns, 120, 3, 0.5)
        changed_returns = returns.clone()
        changed_positions = positions.clone()
        changed_returns[cutoff:] = 0.5
        changed_positions[cutoff:] = 0
        other_prediction, other_fits = online_predictions(data.dates, changed_positions, changed_returns, 120, 3, 0.5)
        torch.testing.assert_close(prediction[:cutoff], other_prediction[:cutoff])
        for before, after in zip(fits, other_fits):
            self.assertLessEqual(pd.Timestamp(before["last_label_end"]), pd.Timestamp(before["first_signal"]))
            if pd.Timestamp(before["first_signal"]) <= data.dates[cutoff]:
                self.assertEqual(before, after)

    def test_phase_zero_matches_base_and_diagnostics_do_not_mutate(self):
        prediction = torch.tensor(sample_data(60).features[..., 0], dtype=torch.float64, device="cuda")
        returns = torch.tensor(sample_data(60).returns, dtype=torch.float64, device="cuda")
        before = prediction.clone()
        diagnostics = policy_diagnostics(prediction, returns, 6)
        expected = backtest(prediction, returns, hold=6)["net_return"].item()
        self.assertAlmostEqual(diagnostics["phase_offsets"][0]["net_return"], expected)
        self.assertEqual(len(diagnostics["phase_offsets"]), 6)
        torch.testing.assert_close(before, prediction)


if __name__ == "__main__":
    unittest.main()
