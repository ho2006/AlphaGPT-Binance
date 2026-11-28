"""End-to-end tests for `run_backtest` and the `backtest` CLI against Parquet fixtures."""

from __future__ import annotations

import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data import (
    ContractSpec,
    MarginBracket,
    ParquetMarketStore,
)
from alphagpt_binance.execution import BacktestConfig, CostModelConfig, run_backtest
from alphagpt_binance.factors import get_seed_factor
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorWeight,
    MacroOffsetConfig,
    RiskEnvelopeConfig,
)
from alphagpt_binance.runtime import HttpResponse, InMemoryHttpTransport, ManualClock

HOUR_MS = 3_600_000


def _test_context() -> RuntimeContext:
    return RuntimeContext(
        clock=ManualClock(datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
        http=InMemoryHttpTransport(
            lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
        ),
    )


def _populate_fixture_store(root: Path, *, hours: int = 120) -> ParquetMarketStore:
    """Create a 4-contract partitioned Parquet fixture with bars, funding, and brackets."""
    store = ParquetMarketStore(root)
    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)

    specs: list[ContractSpec] = []
    brackets: list[MarginBracket] = []
    symbol_params = [
        ("BTCUSDT", 100.0, 0.0012, 8, 0.0001, 20_000_000.0),
        ("ETHUSDT", 50.0, 0.0006, 8, 0.00005, 15_000_000.0),
        ("SOLUSDT", 20.0, -0.0004, 4, -0.0001, 10_000_000.0),
        ("XRPUSDT", 10.0, -0.0010, 1, -0.00005, 8_000_000.0),
    ]

    with store.transaction() as tx:
        for idx, (sym, base_px, drift, fund_interval, fund_rate, qvol) in enumerate(symbol_params):
            opens = start_ms + np.arange(hours, dtype=np.int64) * HOUR_MS
            closes = opens + HOUR_MS - 1
            decisions = opens + HOUR_MS
            step_idx = np.arange(hours, dtype=np.float64)
            # Smooth deterministic price trajectories with small oscillations
            px = base_px * np.exp(drift * step_idx + 0.003 * np.sin(step_idx * 0.4 + idx))
            mark_px = px * (1.0 + 0.0001 * np.cos(step_idx * 0.2))
            qvol_arr = np.full(hours, qvol, dtype=np.float64)
            vol_arr = qvol_arr / px
            nan_col = np.full(hours, math.nan, dtype=np.float64)

            bars_df = pd.DataFrame(
                {
                    "symbol": [sym] * hours,
                    "open_time_ms": opens,
                    "close_time_ms": closes,
                    "decision_bar_ms": decisions,
                    "open": px,
                    "high": px * 1.005,
                    "low": px * 0.995,
                    "close": px,
                    "volume": vol_arr,
                    "quote_volume": qvol_arr,
                    "trade_count": np.full(hours, 250, dtype=np.int64),
                    "taker_buy_volume": vol_arr * 0.52,
                    "taker_buy_quote_volume": qvol_arr * 0.52,
                    "mark_open": mark_px,
                    "mark_high": mark_px * 1.005,
                    "mark_low": mark_px * 0.995,
                    "mark_close": mark_px,
                    "index_open": px,
                    "index_high": px * 1.005,
                    "index_low": px * 0.995,
                    "index_close": px,
                    "premium_open": np.zeros(hours, dtype=np.float64),
                    "premium_high": np.zeros(hours, dtype=np.float64),
                    "premium_low": np.zeros(hours, dtype=np.float64),
                    "premium_close": np.zeros(hours, dtype=np.float64),
                    "open_interest": nan_col,
                    "open_interest_value": nan_col,
                    "top_trader_account_ls_ratio": nan_col,
                    "top_trader_position_ls_ratio": nan_col,
                    "global_account_ls_ratio": nan_col,
                    "taker_buy_sell_vol_ratio": nan_col,
                    "metrics_sample_count": np.zeros(hours, dtype=np.int32),
                }
            )

            funding_times = [int(t) for t in decisions if (int(t) // HOUR_MS) % fund_interval == 0]
            funding_df = pd.DataFrame(
                {
                    "symbol": [sym] * len(funding_times),
                    "funding_time_ms": np.array(funding_times, dtype=np.int64),
                    "funding_rate": np.full(len(funding_times), fund_rate, dtype=np.float64),
                    "funding_interval_hours": np.full(
                        len(funding_times), fund_interval, dtype=np.int32
                    ),
                }
            )

            tx.prepare_symbol_partitions(
                symbol=sym,
                bars_frame=bars_df,
                funding_frame=funding_df,
            )

            specs.append(
                ContractSpec(
                    symbol=sym,
                    pair=sym,
                    contract_type="PERPETUAL",
                    status="TRADING",
                    base_asset=sym.removesuffix("USDT"),
                    quote_asset="USDT",
                    margin_asset="USDT",
                    onboard_date_ms=start_ms - 60 * 24 * HOUR_MS,
                    delivery_date_ms=4_133_404_800_000,
                    price_precision=2,
                    quantity_precision=3,
                    tick_size=0.01,
                    step_size=0.001,
                    min_qty=0.001,
                    min_notional=5.0,
                    maint_margin_percent=2.5,
                    required_margin_percent=5.0,
                    funding_interval_hours=fund_interval,
                    metadata_source="fixture",
                    synced_at_ms=start_ms,
                )
            )
            brackets.append(
                MarginBracket(
                    symbol=sym,
                    bracket=1,
                    initial_leverage=20,
                    notional_floor=0.0,
                    notional_cap=500_000.0,
                    maint_margin_ratio=0.005,
                    cum=0.0,
                    bracket_source="fixture",
                    synced_at_ms=start_ms,
                )
            )

        tx.prepare_metadata(
            contracts=specs,
            brackets=brackets,
            manifest={"schema_version": 1, "fixture": True},
        )
        tx.commit()
    return store


def test_run_backtest_end_to_end_produces_metrics_equity_curve_and_exact_attribution(
    tmp_path: Path,
) -> None:
    store = _populate_fixture_store(tmp_path / "store", hours=120)
    portfolio_cfg = FactorPortfolioConfig(
        name="momentum_and_funding",
        factors=(
            FactorWeight(factor=get_seed_factor("momentum_24h"), weight=0.6),
            FactorWeight(factor=get_seed_factor("funding_carry_24h"), weight=0.4),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.2,
            max_gross_leverage=2.0,
            max_single_exposure=0.35,
            max_net_exposure=0.05,
            no_trade_band=0.02,
            target_annual_volatility=0.30,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )

    result = run_backtest(
        store,
        portfolio_cfg,
        BacktestConfig(
            initial_equity=10_000.0,
            cost_model=CostModelConfig(taker_fee_rate=0.0005, base_slippage_bps=1.0),
            use_dynamic_universe=False,
        ),
    )

    assert result.reconciliation.in_sync is True
    assert result.metrics.decision_bar_count == 120
    assert result.metrics.rebalance_count > 0
    assert result.metrics.liquidation_count == 0
    assert result.metrics.total_fills > 0
    assert result.metrics.total_fees > 0.0
    assert result.metrics.total_slippage_cost > 0.0
    assert result.metrics.total_turnover > 0.0
    assert result.metrics.max_gross_leverage <= 2.0 + 1e-6
    assert result.metrics.max_abs_net_exposure <= 0.05 + 1e-6
    assert len(result.funding_events) > 0
    assert len(result.equity_curve) == 120

    # Verify per-bar attribution frame covers EVERY Decision Bar (including non-cadence bars)
    # and reconstructs composite scores and target exposures.
    attr = result.attribution_frame
    assert not attr.empty
    # Warmup bars where all factors are NaN and positions are flat have no active rows;
    # once active, every Decision Bar (cadence and intermediate) must appear in attribution_frame.
    attr_bars = set(int(x) for x in attr["decision_bar_ms"].unique())
    eq_bars = [int(x) for x in result.equity_curve["decision_bar_ms"]]
    non_cadence_active_bars = [
        b for b in eq_bars[30:] if ((b // HOUR_MS) % portfolio_cfg.rebalance_cadence_hours) != 0
    ]
    assert non_cadence_active_bars
    assert set(non_cadence_active_bars).issubset(attr_bars)
    grouped = attr.groupby(["decision_bar_ms", "symbol"], sort=False).agg(
        score_sum=("score_contribution", "sum"),
        exp_sum=("exposure_contribution", "sum"),
        composite_score=("composite_score", "first"),
        target_exposure=("target_exposure", "first"),
        macro_offset=("macro_offset_exposure", "first"),
    )
    finite_scores = grouped["composite_score"].notna()
    np.testing.assert_allclose(
        grouped.loc[finite_scores, "score_sum"].to_numpy(),
        grouped.loc[finite_scores, "composite_score"].to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        (grouped["exp_sum"] + grouped["macro_offset"]).to_numpy(),
        grouped["target_exposure"].to_numpy(),
        atol=1e-10,
    )


def test_backtest_cli_runs_with_locked_json_config_and_exports_auditable_outputs(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    _populate_fixture_store(store_dir, hours=120)

    portfolio_cfg = FactorPortfolioConfig(
        name="cli_locked_portfolio",
        factors=(
            FactorWeight(factor=get_seed_factor("momentum_24h"), weight=0.7),
            FactorWeight(factor=get_seed_factor("funding_carry_24h"), weight=0.3),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.30,
            max_net_exposure=0.05,
            no_trade_band=0.02,
            target_annual_volatility=None,
        ),
        rebalance_cadence_hours=4,
    )
    config_path = tmp_path / "portfolio.json"
    config_path.write_text(portfolio_cfg.to_json(), encoding="utf-8")

    output_dir = tmp_path / "bt_out"
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            "backtest",
            "--store",
            str(store_dir),
            "--portfolio-config",
            str(config_path),
            "--initial-equity",
            "10000",
            "--no-dynamic-universe",
            "--output-dir",
            str(output_dir),
            "--json",
        ],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0, stderr.getvalue()
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["portfolio_name"] == "cli_locked_portfolio"
    metrics = payload["metrics"]
    for key in (
        "cagr",
        "daily_sharpe",
        "calmar",
        "max_drawdown",
        "liquidation_count",
        "total_turnover",
        "total_fees",
        "total_slippage_cost",
        "total_funding_pnl",
    ):
        assert key in metrics
        assert math.isfinite(float(metrics[key]))

    # Verify exported auditable artifacts exist and parse cleanly
    for filename in (
        "metrics.json",
        "report.md",
        "equity_curve.parquet",
        "attribution.parquet",
        "fills.parquet",
        "funding_events.parquet",
    ):
        path = output_dir / filename
        assert path.is_file(), f"Missing exported file: {filename}"

    eq_df = pq.read_table(output_dir / "equity_curve.parquet").to_pandas()
    attr_df = pq.read_table(output_dir / "attribution.parquet").to_pandas()
    assert len(eq_df) == 120
    assert not attr_df.empty
    report_text = (output_dir / "report.md").read_text(encoding="utf-8")
    assert "cli_locked_portfolio" in report_text
    assert "CAGR" in report_text


def test_backtest_cli_supports_dynamic_universe_and_text_report(tmp_path: Path) -> None:
    store_dir = tmp_path / "store_dyn"
    # 12 days of data with min_listing_days=2 and volume_lookback_days=2 to exercise Universe wiring
    _populate_fixture_store(store_dir, hours=12 * 24)

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            "backtest",
            "--store",
            str(store_dir),
            "--seed-factors",
            "momentum_24h,funding_carry_24h",
            "--min-listing-days",
            "2",
            "--volume-lookback-days",
            "2",
            "--max-single-exposure",
            "0.35",
            "--cadence-hours",
            "4",
        ],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0, stderr.getvalue()
    text = stdout.getvalue()
    assert "CAGR" in text
    assert "Daily Sharpe" in text
    assert "Calmar" in text
    assert "Max Drawdown" in text
    assert "Liquidations" in text
    assert "Turnover" in text
    assert "Fees" in text


def test_backtest_cli_reports_clean_error_when_portfolio_source_missing(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        ["backtest", "--store", str(tmp_path / "missing")],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )
    assert exit_code == 1
    assert "--portfolio-config" in stderr.getvalue()
