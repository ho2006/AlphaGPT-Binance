---
status: accepted
---

# Use atomic market-order rebalancing, dedicated One-Way cross-margin accounts, and exchange state as source of truth in v1 execution

In v1 `Live Mode` and `Canary Mode`, `BinanceLiveBroker` executes portfolio rebalances with slippage-guarded market orders on a dedicated Binance USD-M account configured for One-Way Mode and Cross Margin, reconciling live balances and positions directly against Binance APIs at every startup and `Decision Bar`.

## Considered Options

- **Passive Post-Only / chase limit orders**: Rejected for v1 because partial or missed fills across a 20–30 contract long-short `Universe` break market neutrality (`Net Exposure` drift), complicate order-state recovery, and invalidate alignment with the conservative Taker backtest assumption.
- **Shared account with Hedge Mode or manual positions**: Rejected because mixing discretionary positions with automated rebalancing risks unintended liquidations or forced flattening of human trades.
- **Market orders + dedicated One-Way/Cross account + exchange-as-source-of-truth (Chosen)**: Keeps multi-contract rebalancing atomic, deterministic, and resilient to VPS restarts; local persistence (SQLite) only tracks historical equity peak for the drawdown brake, last processed `Decision Bar`, and audit trails.

## Consequences

- v1 strategies must remain profitable under conservative Taker fees plus dynamic slippage; passive Maker execution is deferred to v2 after live PnL stability is established.
- Startup preflight refuses to run and triggers an alert if the Binance account is not in One-Way Cross Margin mode or holds unmanaged positions.
