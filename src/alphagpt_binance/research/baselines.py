"""Mandatory four-strategy Baseline Suite evaluated identically through BacktestBroker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd
import pyarrow as pa

from alphagpt_binance.execution.backtest_broker import BacktestBroker, BacktestBrokerConfig
from alphagpt_binance.execution.backtest_runner import (
    ATTRIBUTION_SCHEMA,
    BacktestResult,
    _compute_backtest_metrics,
)
from alphagpt_binance.execution.broker import CostModelConfig
from alphagpt_binance.factors import FactorSpec, get_seed_factors
from alphagpt_binance.portfolio import RiskEnvelopeConfig
from alphagpt_binance.research.combiners import FoldFactorFit
from alphagpt_binance.research.holdout import format_utc_ms
from alphagpt_binance.research.walk_forward import (
    LoadedMarketContext,
    WalkForwardFoldSpec,
    _extract_bar_market_states,
    replay_walk_forward_oos,
)

BASELINE_NAMES: tuple[str, ...] = (
    "btc_buy_and_hold",
    "equal_weight_funding_carry",
    "cross_sectional_momentum",
    "equal_weight_seed_factors",
)

BASELINE_LABELS: dict[str, str] = {
    "btc_buy_and_hold": "BTC Buy & Hold (1.0x Perp)",
    "equal_weight_funding_carry": "Equal-Weight Funding Carry",
    "cross_sectional_momentum": "Cross-Sectional Momentum",
    "equal_weight_seed_factors": "Equal-Weight Seed Factors",
}


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Single Baseline Suite benchmark evaluated on the exact OOS window and cost model."""

    name: str
    label: str
    backtest: BacktestResult

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            **self.backtest.to_report_dict(),
        }


def baseline_seed_factor_specs() -> tuple[FactorSpec, ...]:
    """Return all curated seed FactorSpecs required to execute the mandatory Baseline Suite."""
    return get_seed_factors()


def _run_btc_buy_and_hold(
    *,
    ctx: LoadedMarketContext,
    oos_start_idx: int,
    oos_end_idx: int,
    initial_equity: float,
    cost_model: CostModelConfig,
    reference_symbol: str = "BTCUSDT",
) -> BacktestResult:
    panel = ctx.panel
    btc_sym = reference_symbol if reference_symbol in panel.symbols else panel.symbols[0]
    btc_col = panel.symbols.index(btc_sym)

    close_mat = panel.get_field("close")
    high_mat = panel.get_field("high")
    low_mat = panel.get_field("low")
    qvol_mat = panel.get_field("quote_volume")
    mark_close_mat = panel.get_field("mark_close")
    mark_high_mat = panel.get_field("mark_high")
    mark_low_mat = panel.get_field("mark_low")

    broker = BacktestBroker(
        specs=ctx.specs,
        brackets=ctx.brackets,
        config=BacktestBrokerConfig(
            initial_equity=initial_equity,
            cost_model=cost_model,
        ),
    )

    entered = False
    rebalance_count = 0
    equity_rows: list[dict[str, Any]] = []

    for t_idx in range(oos_start_idx, oos_end_idx + 1):
        bar_ms = int(panel.decision_bars_ms[t_idx])
        bar_utc = format_utc_ms(bar_ms)
        market_states = _extract_bar_market_states(
            panel=panel,
            t_idx=t_idx,
            bar_ms=bar_ms,
            close_mat=close_mat,
            high_mat=high_mat,
            low_mat=low_mat,
            qvol_mat=qvol_mat,
            mark_close_mat=mark_close_mat,
            mark_high_mat=mark_high_mat,
            mark_low_mat=mark_low_mat,
        )
        broker.advance_bar(bar_ms, market_states)

        bar_funding_pnl = 0.0
        due_settlements = ctx.funding_schedule.get(t_idx)
        if due_settlements:
            settled = broker.settle_funding(bar_ms, due_settlements)
            bar_funding_pnl = sum(ev.cash_flow for ev in settled)

        snap_pre = broker.get_account_snapshot()
        bar_fees = 0.0
        bar_slippage = 0.0
        bar_turnover = 0.0
        bar_fill_count = 0
        rebalanced = False

        force_flat = bool(ctx.force_flatten_matrix[t_idx, btc_col])
        if not snap_pre.liquidated and btc_sym in market_states:
            if force_flat and btc_sym in broker.get_positions():
                res = broker.execute_target_exposures(
                    bar_ms,
                    {btc_sym: 0.0},
                    force_flatten_symbols=(btc_sym,),
                    reason="force_flatten",
                )
                rebalanced = True
                rebalance_count += 1
                bar_fill_count = len(res.fills)
                bar_fees = sum(f.fee for f in res.fills)
                bar_slippage = sum(f.slippage_cost for f in res.fills)
                if snap_pre.equity > 0.0:
                    bar_turnover = sum(f.notional for f in res.fills) / snap_pre.equity
            elif not entered and not force_flat:
                res = broker.execute_target_exposures(
                    bar_ms,
                    {btc_sym: 1.0},
                    reason="rebalance",
                )
                entered = True
                rebalanced = True
                rebalance_count += 1
                bar_fill_count = len(res.fills)
                bar_fees = sum(f.fee for f in res.fills)
                bar_slippage = sum(f.slippage_cost for f in res.fills)
                if snap_pre.equity > 0.0:
                    bar_turnover = sum(f.notional for f in res.fills) / snap_pre.equity

        snap_post = broker.get_account_snapshot()
        equity_rows.append(
            {
                "decision_bar_ms": bar_ms,
                "decision_bar_utc": bar_utc,
                "wallet_balance": snap_post.wallet_balance,
                "unrealized_pnl": snap_post.unrealized_pnl,
                "equity": snap_post.equity,
                "peak_equity": snap_post.peak_equity,
                "drawdown": snap_post.drawdown,
                "gross_leverage": snap_post.gross_leverage,
                "net_exposure": snap_post.net_exposure,
                "vol_scale": 1.0,
                "drawdown_scale": 1.0,
                "kill_switch_triggered": False,
                "liquidated": snap_post.liquidated,
                "rebalanced": rebalanced,
                "bar_fees": bar_fees,
                "bar_slippage_cost": bar_slippage,
                "bar_funding_pnl": bar_funding_pnl,
                "bar_turnover": bar_turnover,
                "fill_count": bar_fill_count,
            }
        )

    equity_curve = pd.DataFrame(equity_rows)
    empty_attr = pa.Table.from_pylist([], schema=ATTRIBUTION_SCHEMA).to_pandas()
    final_snap = broker.get_account_snapshot()
    metrics = _compute_backtest_metrics(
        equity_curve=equity_curve,
        initial_equity=initial_equity,
        rebalance_count=rebalance_count,
        total_fills=len(broker.fills),
        final_snap=final_snap,
        kill_switch_triggered=False,
    )
    return BacktestResult(
        portfolio_name="btc_buy_and_hold",
        metrics=metrics,
        equity_curve=equity_curve,
        attribution_frame=empty_attr,
        fills=broker.fills,
        funding_events=broker.funding_events,
        liquidation_events=broker.liquidation_events,
        reconciliation=broker.reconcile(),
    )


def _run_equal_weight_factor_baseline(
    *,
    name: str,
    factor_specs: Sequence[FactorSpec],
    ctx: LoadedMarketContext,
    oos_start_idx: int,
    oos_end_idx: int,
    initial_equity: float,
    cost_model: CostModelConfig,
    risk_envelope: RiskEnvelopeConfig,
    rebalance_cadence_hours: int,
) -> BacktestResult:
    bars_ms = ctx.panel.decision_bars_ms
    single_fold = WalkForwardFoldSpec(
        fold_id=0,
        train_start_idx=0,
        train_end_idx=max(0, oos_start_idx - 1),
        test_start_idx=oos_start_idx,
        test_end_idx=oos_end_idx,
        train_start_ms=int(bars_ms[0]),
        train_end_ms=int(bars_ms[max(0, oos_start_idx - 1)]),
        max_train_label_end_ms=int(bars_ms[max(0, oos_start_idx - 1)]),
        purge_hours=0,
        embargo_hours=0,
        test_start_ms=int(bars_ms[oos_start_idx]),
        test_end_ms=int(bars_ms[oos_end_idx]),
    )
    eq = 1.0 / len(factor_specs)
    weights = {spec.name: eq for spec in factor_specs}
    zeros = {spec.name: 0.0 for spec in factor_specs}
    ones = {spec.name: 1.0 for spec in factor_specs}
    static_fit = FoldFactorFit(
        method="icir",
        factor_weights=weights,
        factor_mean_ic=zeros,
        factor_icir=zeros,
        factor_turnover=zeros,
        scaler_means=zeros,
        scaler_stds=ones,
        n_train_bars=0,
        n_train_samples=0,
        fallback_equal_weight=True,
    )
    scoped_ctx = replace(ctx, factor_specs=tuple(factor_specs))
    bt_result, _folds, _cfg = replay_walk_forward_oos(
        ctx=scoped_ctx,
        fold_specs=(single_fold,),
        fold_fits=(static_fit,),
        portfolio_name=name,
        risk_envelope=risk_envelope,
        cost_model=cost_model,
        initial_equity=initial_equity,
        rebalance_cadence_hours=rebalance_cadence_hours,
        record_attribution=False,
    )
    return bt_result


def run_baseline_suite(
    *,
    ctx: LoadedMarketContext,
    oos_start_idx: int,
    oos_end_idx: int,
    initial_equity: float,
    cost_model: CostModelConfig,
    risk_envelope: RiskEnvelopeConfig,
    rebalance_cadence_hours: int,
    seed_factor_catalog: Sequence[FactorSpec] | None = None,
) -> dict[str, BaselineResult]:
    """Run all four mandatory Baseline Suite benchmarks on identical OOS bars and cost model."""
    btc_bt = _run_btc_buy_and_hold(
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=initial_equity,
        cost_model=cost_model,
    )

    funding_specs = get_seed_factors(categories=("funding_carry",))
    carry_bt = _run_equal_weight_factor_baseline(
        name="equal_weight_funding_carry",
        factor_specs=funding_specs,
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=initial_equity,
        cost_model=cost_model,
        risk_envelope=risk_envelope,
        rebalance_cadence_hours=rebalance_cadence_hours,
    )

    momentum_specs = get_seed_factors(categories=("trend_momentum",))
    mom_bt = _run_equal_weight_factor_baseline(
        name="cross_sectional_momentum",
        factor_specs=momentum_specs,
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=initial_equity,
        cost_model=cost_model,
        risk_envelope=risk_envelope,
        rebalance_cadence_hours=rebalance_cadence_hours,
    )

    all_seeds = (
        tuple(seed_factor_catalog) if seed_factor_catalog is not None else get_seed_factors()
    )
    seed_bt = _run_equal_weight_factor_baseline(
        name="equal_weight_seed_factors",
        factor_specs=all_seeds,
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=initial_equity,
        cost_model=cost_model,
        risk_envelope=risk_envelope,
        rebalance_cadence_hours=rebalance_cadence_hours,
    )

    ordered: dict[str, BaselineResult] = {
        "btc_buy_and_hold": BaselineResult(
            name="btc_buy_and_hold",
            label=BASELINE_LABELS["btc_buy_and_hold"],
            backtest=btc_bt,
        ),
        "equal_weight_funding_carry": BaselineResult(
            name="equal_weight_funding_carry",
            label=BASELINE_LABELS["equal_weight_funding_carry"],
            backtest=carry_bt,
        ),
        "cross_sectional_momentum": BaselineResult(
            name="cross_sectional_momentum",
            label=BASELINE_LABELS["cross_sectional_momentum"],
            backtest=mom_bt,
        ),
        "equal_weight_seed_factors": BaselineResult(
            name="equal_weight_seed_factors",
            label=BASELINE_LABELS["equal_weight_seed_factors"],
            backtest=seed_bt,
        ),
    }
    return ordered
