---
status: accepted
---

# Focus exclusively on mid-frequency USD-M perpetuals with interpretable factor portfolios

This repository focuses strictly on Binance USDT-margined (USD-M) perpetual futures at mid-to-low frequencies (1h/4h bars across a dynamic liquid Universe) using a two-layer interpretable modeling paradigm: explicit causal factor expressions combined through an attributable portfolio layer.

## Considered Options

- **Keep Spot, tick-level `aggTrades` orderflow, black-box neural nets (GRU/recursive), and the Streamlit dashboard alongside USD-M research**: Rejected because maintaining four divergent tracks created cross-module coupling, bloated dead code (~30 archived experiment snapshots and UI plumbing), and 28-day black-box experiments that contradicted interpretable factor research and failed to generalize out-of-sample.
- **Pure mid/low-frequency USD-M perpetuals with interpretable factors and CLI/report output (Chosen)**: Concentrates engineering effort on a single domain, multiplies independent cross-sectional sample size via a dynamic liquid Universe, and keeps every live position fully attributable to explicit factors.

## Consequences

- All legacy spot code (`engine.py`, `adaptive.py`, `daily.py`, `backtest.py`, spot fetchers), spot data snapshots, tick-level `aggTrades` DuckDB code, archived `research/*` outputs, and the `dashboard/` UI are removed from the active tree (remaining accessible via git history).
- Microstructure/orderbook execution optimization and lightweight monitoring UIs are explicitly deferred until the core factor portfolio proves stable net alpha in Purged Walk-Forward validation and Dry-Run Mode.
