"""Pure-CPU unified Broker protocol, compounding BacktestBroker, and historical replay."""

from __future__ import annotations

from alphagpt_binance.execution.backtest_broker import BacktestBroker, BacktestBrokerConfig
from alphagpt_binance.execution.backtest_runner import (
    ATTRIBUTION_SCHEMA,
    EQUITY_CURVE_SCHEMA,
    FILLS_SCHEMA,
    FUNDING_EVENTS_SCHEMA,
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    export_backtest_result,
    run_backtest,
)
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    BarMarketState,
    Broker,
    CostModelConfig,
    ExecutionError,
    FillRecord,
    FundingEvent,
    FundingSettlementInput,
    LiquidationEvent,
    OrderSide,
    PositionSnapshot,
    RebalanceResult,
    ReconciliationReport,
    compute_dynamic_slippage_frac,
    compute_maintenance_margin,
    quantize_step_size,
)

__all__ = [
    "ATTRIBUTION_SCHEMA",
    "EQUITY_CURVE_SCHEMA",
    "FILLS_SCHEMA",
    "FUNDING_EVENTS_SCHEMA",
    "AccountSnapshot",
    "BacktestBroker",
    "BacktestBrokerConfig",
    "BacktestConfig",
    "BacktestMetrics",
    "BacktestResult",
    "BarMarketState",
    "Broker",
    "CostModelConfig",
    "ExecutionError",
    "FillRecord",
    "FundingEvent",
    "FundingSettlementInput",
    "LiquidationEvent",
    "OrderSide",
    "PositionSnapshot",
    "RebalanceResult",
    "ReconciliationReport",
    "compute_dynamic_slippage_frac",
    "compute_maintenance_margin",
    "export_backtest_result",
    "quantize_step_size",
    "run_backtest",
]
