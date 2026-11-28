---
status: accepted
---

# Replace NautilusTrader with a lightweight unified Binance USD-M Broker

We remove NautilusTrader and implement a focused, pure-Python `Broker` protocol (`BacktestBroker`, `DryRunBroker`, `BinanceLiveBroker`) directly on top of Binance USD-M REST and WebSocket APIs, so historical backtesting, Mainnet-feed Dry-Run Mode, and Live Mode execute the exact same factor, portfolio, and Risk Envelope code.

## Considered Options

- **Retain and upgrade NautilusTrader (1.231.0 → 2.x RC)**: Rejected because 1h/4h multi-symbol periodic rebalancing does not benefit from a sub-microsecond Rust/Cython L3 engine, while NautilusTrader forced a second execution state machine, lagged Python 3.14/3.13 packaging stability, and still required custom funding and replay wrappers.
- **Unified pure-Python `Broker` directly against Binance USD-M (Chosen)**: Eliminates research-to-production translation drift, natively supports Mainnet-feed Dry-Run Mode with realistic cross-margin funding and dynamic slippage, and keeps live reconciliation transparent and testable.

## Consequences

- We own Binance USD-M signing, rate limiting, exchange filter rounding, order reconciliation, and reconnect handling directly, which must be covered by deterministic unit tests and Canary Mode verification before live capital is risked.
- If the project ever expands to sub-second L2/L3 market-making or multi-exchange routing, this decision should be revisited.
