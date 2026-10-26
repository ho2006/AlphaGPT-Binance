import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from model_core.futures import run, simulate


class FuturesAccountingTests(unittest.TestCase):
    def market(self, entries, exits, funding=None, low=None, high=None):
        def tensor(values):
            return torch.tensor(values, dtype=torch.float64).reshape(-1, 1)
        return tuple(tensor(value) for value in (entries, exits, funding or [0] * len(entries), low or [min(a, b) for a, b in zip(entries, exits)], high or [max(a, b) for a, b in zip(entries, exits)]))

    def test_short_profit_funding_and_entry_exit_costs(self):
        result = simulate(torch.tensor([[-1.0], [-1.0]]), self.market([100, 90], [90, 80], [1, 2]), hold=1, cost=0.001)
        self.assertAlmostEqual(result["net_return"].item(), 0.1 + 0.015 - 0.0005 - 0.0004)
        self.assertAlmostEqual(result["quantity"][1].item(), -0.005)

    def test_reversal_charges_both_legs(self):
        result = simulate(torch.tensor([[1.0], [-1.0]]), self.market([100, 100], [100, 100]), hold=1, cost=0.001)
        self.assertAlmostEqual(result["net_return"].item(), -0.002)
        self.assertAlmostEqual(result["daily_trade_rate"].item(), 9)
        self.assertEqual(result["round_trips"].item(), 2)
        self.assertEqual(result["annual_one_way_trades"].item(), 2 * result["annual_round_trips"].item())

    def test_daily_sharpe_matches_independent_equity_calculation(self):
        entries = [100 + i for i in range(19)]
        exits = [price + (2 if i % 3 else -1) for i, price in enumerate(entries)]
        result = simulate(torch.ones(19, 1), self.market(entries, exits))
        daily = result["equity"][[5, 11, 17, 18], 0]
        returns = daily / torch.cat((torch.ones(1), daily[:-1])) - 1
        expected = returns.mean() / returns.std(unbiased=False) * 365 ** 0.5
        self.assertAlmostEqual(result["daily_sharpe"].item(), expected.item())

    def test_flat_sharpe_and_completed_round_trips_are_zero(self):
        result = simulate(torch.zeros(12, 1), self.market([100] * 12, [100] * 12))
        self.assertEqual(result["daily_sharpe"].item(), 0)
        self.assertEqual(result["annual_round_trips"].item(), 0)

    def test_funding_sign_and_zero_activity_bonus_for_losing_churn(self):
        market = self.market([100] * 6, [100] * 6, [0.1] * 6)
        long = simulate(torch.ones(6, 1), market)
        short = simulate(-torch.ones(6, 1), market)
        self.assertGreater(short["net_return"].item(), long["net_return"].item())
        self.assertLess(long["reward"].item(), 0)
        flat = simulate(torch.zeros(6, 1), market)
        self.assertEqual(flat["reward"].item(), 0)

    def test_mark_price_liquidation_is_absorbing(self):
        result = simulate(-torch.ones(2, 1), self.market([100, 100], [100, 50], high=[400, 100]), hold=1)
        self.assertEqual(result["liquidations"].item(), 1)
        self.assertEqual(result["net_return"].item(), -1)
        self.assertEqual(result["quantity"].sum().item(), 0)

    def test_cuda_required(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                run(Path("unused"), Path("unused"))

    def test_reject_invalid_prices(self):
        with self.assertRaises(ValueError):
            simulate(torch.ones(1, 1), self.market([0], [1]))

    def test_invalid_regularization_rejected_before_io(self):
        with patch("torch.cuda.is_available", return_value=True):
            for value in (-1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    run(Path("unused"), Path("unused"), weight_decay=value)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_batch_matches_individual_accounting(self):
        market = self.market([100, 90, 95, 100, 105, 90], [90, 95, 100, 105, 90, 100], [0.1] * 6)
        scores = torch.tensor([[1, -1, 0], [-1, 1, 0], [0, 1, -1], [1, -1, 0], [-1, 0, 1], [0, 1, -1]], dtype=torch.float64)[..., None]
        batch = simulate(scores.cuda(), tuple(value.cuda() for value in market), hold=1)
        for index in range(3):
            single = simulate(scores[:, index], market, hold=1)
            for key in ("net_return", "reward", "daily_trade_rate"):
                self.assertAlmostEqual(batch[key][index].item(), single[key].item(), places=12)


if __name__ == "__main__":
    unittest.main()
