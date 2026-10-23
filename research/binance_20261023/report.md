# Binance CUDA factor research

Data: 2023-01-31 00:00:00+00:00 to 2026-10-22 12:00:00+00:00 (UTC signal timestamps).
Selected on validation only: ridge_h6_l0.1_t1.0.

| Metric | Held-out test |
|---|---:|
| Net return | -26.06% |
| Maximum drawdown | 40.50% |
| Daily Sharpe (365 days) | -1.291 |
| PnL on 10,000 USDT | -2605.61 USDT |
| Buy and hold return | -14.51% |
| Double-cost return | -32.66% |

| Symbol | Test net return |
|---|---:|
| BTCUSDT | -19.98% |
| ETHUSDT | -41.34% |
| BNBUSDT | -16.85% |

Spot long/cash only, no leverage. Three independent sleeves start with equal capital.
Signals use closed candles; entry at next open; daily decisions held for six 4h bars.
Assumed one-way fee 10 bp plus slippage 2 bp, including final liquidation.
2023–2024 training, 2025 validation, 2026 held out. One boundary bar is purged.
42 candidates were compared on validation; test outcomes did not choose parameters.
The cash candidate can win. Positive backtest PnL is not a guarantee of future profit.
No account-specific fees, market-impact calibration, live order execution or forward paper trading were tested.
