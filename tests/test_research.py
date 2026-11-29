"""TDD tests for Sealed Holdout guard, Purged Walk-Forward, Baseline Suite, and research CLI."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphagpt_binance.data import ContractSpec, MarginBracket, ParquetMarketStore
from alphagpt_binance.research.holdout import (
    SealedHoldoutGuard,
    SealedHoldoutPolicy,
    SealedHoldoutViolationError,
)
from alphagpt_binance.runtime import ManualClock

HOUR_MS = 3_600_000


def _populate_multi_year_store(
    root: Path,
    *,
    start_utc: datetime = datetime(2023, 1, 1, 0, 0, tzinfo=UTC),
    days: int = 1095,
    symbols_cfg: tuple[tuple[str, float, float, int, float, float], ...] | None = None,
) -> ParquetMarketStore:
    """Create a deterministic multi-year USD-M ParquetMarketStore fixture."""
    store = ParquetMarketStore(root)
    start_ms = int(start_utc.timestamp() * 1000)
    hours = days * 24

    if symbols_cfg is None:
        symbols_cfg = (
            ("BTCUSDT", 20_000.0, 0.00004, 8, 0.00010, 50_000_000.0),
            ("ETHUSDT", 1_500.0, 0.00003, 8, 0.00008, 30_000_000.0),
            ("SOLUSDT", 30.0, 0.00005, 8, -0.00012, 20_000_000.0),
            ("BNBUSDT", 300.0, 0.00001, 8, -0.00005, 15_000_000.0),
            ("XRPUSDT", 0.50, -0.00002, 4, 0.00015, 12_000_000.0),
            ("ADAUSDT", 0.35, -0.00003, 8, -0.00008, 10_000_000.0),
        )

    opens = start_ms + np.arange(hours, dtype=np.int64) * HOUR_MS
    closes = opens + HOUR_MS - 1
    decisions = opens + HOUR_MS
    step_idx = np.arange(hours, dtype=np.float64)
    # Multi-regime macro wave so bull and bear periods both occur cleanly
    macro_wave = 0.22 * np.sin(2.0 * math.pi * step_idx / (180.0 * 24.0))

    specs: list[ContractSpec] = []
    brackets: list[MarginBracket] = []

    with store.transaction() as tx:
        for idx, (sym, base_px, drift, fund_interval, base_funding, qvol) in enumerate(symbols_cfg):
            phase = 0.7 * idx
            idio_cycle = 0.08 * np.sin(2.0 * math.pi * step_idx / (45.0 * 24.0) + phase)
            short_osc = 0.015 * np.cos(2.0 * math.pi * step_idx / 72.0 + phase)
            px = base_px * np.exp(drift * step_idx + macro_wave + idio_cycle + short_osc)
            mark_px = px * (1.0 + 0.0002 * np.sin(step_idx * 0.1 + idx))
            qvol_arr = qvol * (1.0 + 0.25 * np.sin(step_idx * 0.05 + idx))
            vol_arr = qvol_arr / px
            oi_val = qvol_arr * (4.0 + 0.3 * np.cos(step_idx * 0.03 + idx))
            oi_qty = oi_val / px
            taker_ratio = 0.5 + 0.08 * np.sin(step_idx * 0.08 + idx)

            bars_df = pd.DataFrame(
                {
                    "symbol": [sym] * hours,
                    "open_time_ms": opens,
                    "close_time_ms": closes,
                    "decision_bar_ms": decisions,
                    "open": px,
                    "high": px * 1.006,
                    "low": px * 0.994,
                    "close": px,
                    "volume": vol_arr,
                    "quote_volume": qvol_arr,
                    "trade_count": np.full(hours, 400, dtype=np.int64),
                    "taker_buy_volume": vol_arr * taker_ratio,
                    "taker_buy_quote_volume": qvol_arr * taker_ratio,
                    "mark_open": mark_px,
                    "mark_high": mark_px * 1.006,
                    "mark_low": mark_px * 0.994,
                    "mark_close": mark_px,
                    "index_open": px,
                    "index_high": px * 1.006,
                    "index_low": px * 0.994,
                    "index_close": px,
                    "premium_open": (mark_px - px) / px,
                    "premium_high": (mark_px - px) / px + 0.0001,
                    "premium_low": (mark_px - px) / px - 0.0001,
                    "premium_close": (mark_px - px) / px,
                    "open_interest": oi_qty,
                    "open_interest_value": oi_val,
                    "top_trader_account_ls_ratio": 1.0 + 0.1 * np.sin(step_idx * 0.04 + idx),
                    "top_trader_position_ls_ratio": 1.0 + 0.1 * np.cos(step_idx * 0.04 + idx),
                    "global_account_ls_ratio": 1.0 + 0.05 * np.sin(step_idx * 0.02 + idx),
                    "taker_buy_sell_vol_ratio": taker_ratio / (1.0 - taker_ratio),
                    "metrics_sample_count": np.full(hours, 12, dtype=np.int32),
                }
            )

            f_mask = ((decisions // HOUR_MS) % fund_interval) == 0
            f_times = decisions[f_mask]
            f_rates = base_funding + 0.00005 * np.sin(np.arange(f_times.size) * 0.1 + idx)
            funding_df = pd.DataFrame(
                {
                    "symbol": [sym] * int(f_times.size),
                    "funding_time_ms": f_times.astype(np.int64),
                    "funding_rate": f_rates.astype(np.float64),
                    "funding_interval_hours": np.full(
                        int(f_times.size), fund_interval, dtype=np.int32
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
                    onboard_date_ms=start_ms - 90 * 24 * HOUR_MS,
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
            manifest={"schema_version": 1, "fixture": True, "days": days},
        )
        tx.commit()
    return store


def test_sealed_holdout_guard_blocks_reads_and_requests_into_recent_six_months(
    tmp_path: Path,
) -> None:
    store = _populate_multi_year_store(
        tmp_path / "store",
        start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        days=366,  # full 2024: latest decision bar = 2025-01-01T00:00:00Z
    )
    guard = SealedHoldoutGuard(SealedHoldoutPolicy(holdout_months=6, allow_final_unlock=False))
    bounds = guard.inspect_bounds(store)

    assert bounds.holdout_end_ms == int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    assert bounds.holdout_start_ms == int(datetime(2024, 7, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    assert bounds.dev_end_ms == bounds.holdout_start_ms - HOUR_MS

    # Requesting an end timestamp inside the Sealed Holdout must raise immediately.
    with pytest.raises(SealedHoldoutViolationError, match="Sealed Holdout"):
        guard.resolve_window(
            bounds,
            start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            end_utc=datetime(2024, 10, 1, 0, 0, tzinfo=UTC),
        )

    # Guarded store wrapper physically refuses bar and funding reads inside Sealed Holdout.
    guarded = guard.guard_store(store, bounds)
    allowed_bars = guarded.read_bars_1h("BTCUSDT")
    assert not allowed_bars.empty
    assert int(allowed_bars["decision_bar_ms"].max()) <= bounds.dev_end_ms

    with pytest.raises(SealedHoldoutViolationError, match="Sealed Holdout"):
        guarded.read_bars_1h("BTCUSDT", end_decision_bar_ms=bounds.holdout_start_ms)

    with pytest.raises(SealedHoldoutViolationError, match="Sealed Holdout"):
        guarded.read_bars_1h("BTCUSDT", start_open_ms=bounds.holdout_start_ms)

    with pytest.raises(SealedHoldoutViolationError, match="Sealed Holdout"):
        guarded.read_funding_rates("BTCUSDT", end_ms=bounds.holdout_start_ms)

    with pytest.raises(SealedHoldoutViolationError, match="Sealed Holdout"):
        guarded.read_funding_rates("BTCUSDT", start_ms=bounds.holdout_start_ms)

    with pytest.raises(SealedHoldoutViolationError, match="read-only"):
        guarded.transaction()


def test_sealed_holdout_guard_allows_single_final_unlock_and_records_protocol_hashes(
    tmp_path: Path,
) -> None:
    store = _populate_multi_year_store(
        tmp_path / "store",
        start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        days=366,
    )
    registry_path = tmp_path / "holdout_registry.json"
    clock = ManualClock(datetime(2026, 3, 15, 12, 0, tzinfo=UTC))

    guard = SealedHoldoutGuard(
        SealedHoldoutPolicy(
            holdout_months=6,
            allow_final_unlock=True,
            registry_path=registry_path,
        )
    )
    bounds = guard.inspect_bounds(store)
    fingerprint = guard.build_protocol_fingerprint(
        store=store,
        bounds=bounds,
        config_payload={"combiner": "ridge", "cadence_hours": 4},
        factor_expressions=("cs_rank(ts_pct_change(close, 24))",),
        clock=clock,
    )
    assert len(fingerprint.dataset_hash) == 64
    assert len(fingerprint.config_hash) == 64
    assert len(fingerprint.protocol_hash) == 64
    assert fingerprint.mode == "final_holdout_unlock"
    assert fingerprint.executed_at_utc == "2026-03-15T12:00:00Z"

    # First final unlock succeeds and persists protocol metadata.
    guard.consume_final_unlock(fingerprint)
    assert registry_path.is_file()
    ledger = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(ledger["consumptions"]) == 1
    assert ledger["consumptions"][0]["protocol_hash"] == fingerprint.protocol_hash
    assert ledger["consumptions"][0]["dataset_hash"] == fingerprint.dataset_hash

    # Second attempt on the same dataset & holdout window must be blocked.
    with pytest.raises(SealedHoldoutViolationError, match="already been consumed"):
        guard.consume_final_unlock(fingerprint)


def test_forward_net_labels_deduct_funding_settlement_and_demean_cross_sectionally() -> None:
    from alphagpt_binance.execution.broker import FundingSettlementInput
    from alphagpt_binance.factors.panel import FactorPanel
    from alphagpt_binance.research.combiners import compute_forward_net_labels

    base_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    bars_ms = base_ms + np.arange(1, 7, dtype=np.int64) * HOUR_MS  # 6 bars: idx 0..5
    symbols = ("AAAUSDT", "BBBUSDT", "CCCUSDT")

    # Horizon = 2 hours at t=0 -> t=2:
    #   AAA: 100 -> 102 (+2.0%), funding in (t0, t2]: +0.001 (t1), +0.002 (t2) -> net = +0.017
    #   BBB: 100 -> 100 (0.0%),  funding at t0 (+0.05, excluded) & -0.001 (t2) -> net = +0.001
    #   CCC: 100 -> 98  (-2.0%), no funding -> net = -0.020
    close = np.array(
        [
            [100.0, 100.0, 100.0],
            [101.0, 100.0, 99.0],
            [102.0, 100.0, 98.0],
            [102.0, 100.0, 98.0],
            [102.0, 100.0, 98.0],
            [102.0, 100.0, 98.0],
        ],
        dtype=np.float64,
    )
    mask = np.ones((6, 3), dtype=bool)
    panel = FactorPanel(
        decision_bars_ms=bars_ms,
        symbols=symbols,
        fields={"close": close},
        universe_mask=mask,
    )
    funding_schedule = {
        0: [
            FundingSettlementInput(
                funding_time_ms=int(bars_ms[0]),
                symbol="BBBUSDT",
                funding_rate=0.05,
                funding_interval_hours=8,
            )
        ],
        1: [
            FundingSettlementInput(
                funding_time_ms=int(bars_ms[1]),
                symbol="AAAUSDT",
                funding_rate=0.001,
                funding_interval_hours=1,
            )
        ],
        2: [
            FundingSettlementInput(
                funding_time_ms=int(bars_ms[2]),
                symbol="AAAUSDT",
                funding_rate=0.002,
                funding_interval_hours=1,
            ),
            FundingSettlementInput(
                funding_time_ms=int(bars_ms[2]),
                symbol="BBBUSDT",
                funding_rate=-0.001,
                funding_interval_hours=1,
            ),
        ],
    }

    labels = compute_forward_net_labels(panel, funding_schedule, horizon_hours=2)

    expected_raw_t0 = np.array([0.017, 0.001, -0.020], dtype=np.float64)
    np.testing.assert_allclose(labels.net_returns[0], expected_raw_t0, atol=1e-12)
    expected_demeaned_t0 = expected_raw_t0 - float(np.mean(expected_raw_t0))
    np.testing.assert_allclose(labels.demeaned_labels[0], expected_demeaned_t0, atol=1e-12)
    assert abs(float(np.sum(labels.demeaned_labels[0]))) < 1e-12
    assert int(labels.label_end_bar_ms[0]) == int(bars_ms[2])
    # Last H=2 bars have no future target inside panel and must be NaN.
    assert np.all(np.isnan(labels.demeaned_labels[-2:]))


def test_interpretable_combiners_learn_signal_direction_sparsity_and_turnover_stickiness() -> None:
    from alphagpt_binance.research.combiners import CombinerConfig, fit_factor_combiner

    rng = np.random.default_rng(42)
    t_len, n_syms = 240, 8
    mask = np.ones((t_len, n_syms), dtype=bool)

    # Smooth predictive signal + inverted signal + high-turnover pure noise
    raw_base = np.cumsum(rng.normal(0.0, 0.15, size=(t_len, n_syms)), axis=0)
    strong = raw_base.copy()
    anti = -raw_base.copy()
    # High-turnover sign-flipping noise
    noise = (
        rng.normal(0.0, 1.0, size=(t_len, n_syms))
        * (np.where(np.arange(t_len) % 2 == 0, 1.0, -1.0)[:, None])
    )

    # Forward demeaned labels driven by cross-sectionally demeaned strong signal + small noise
    cs_strong = strong - np.mean(strong, axis=1, keepdims=True)
    cs_strong /= np.std(cs_strong, axis=1, keepdims=True) + 1e-12
    labels = 0.01 * cs_strong + rng.normal(0.0, 0.002, size=(t_len, n_syms))
    labels -= np.mean(labels, axis=1, keepdims=True)

    factor_mats = {"strong": strong, "anti": anti, "noise": noise}

    for method in ("icir", "ridge", "elastic_net", "turnover_aware"):
        cfg = CombinerConfig(
            method=method,
            l2_alpha=0.1,
            l1_ratio=0.5,
            turnover_penalty=0.02,
            factor_turnover_penalty=0.05,
        )
        fit = fit_factor_combiner(
            factor_matrices=factor_mats,
            demeaned_labels=labels,
            universe_mask=mask,
            config=cfg,
        )
        weights = fit.factor_weights
        assert abs(sum(abs(v) for v in weights.values()) - 1.0) < 1e-9
        assert weights["strong"] > 0.25, (
            f"{method} failed to learn positive strong weight: {weights}"
        )
        assert weights["anti"] < -0.25, f"{method} failed to learn negative anti weight: {weights}"
        assert abs(weights["noise"]) < abs(weights["strong"])
        assert fit.factor_icir["strong"] > 1.0
        assert fit.factor_icir["anti"] < -1.0

    # Elastic-net with higher L1 penalty suppresses noise further than ridge
    ridge_fit = fit_factor_combiner(
        factor_matrices=factor_mats,
        demeaned_labels=labels,
        universe_mask=mask,
        config=CombinerConfig(method="ridge", l2_alpha=0.01),
    )
    enet_fit = fit_factor_combiner(
        factor_matrices=factor_mats,
        demeaned_labels=labels,
        universe_mask=mask,
        config=CombinerConfig(method="elastic_net", l2_alpha=0.004, l1_ratio=0.9),
    )
    assert abs(enet_fit.factor_weights["noise"]) <= abs(ridge_fit.factor_weights["noise"]) + 1e-9

    # Turnover-aware combiner stays measurably closer to previous fold weights
    prev_w = {"strong": 0.90, "anti": -0.10, "noise": 0.0}
    free_fit = fit_factor_combiner(
        factor_matrices=factor_mats,
        demeaned_labels=labels,
        universe_mask=mask,
        config=CombinerConfig(
            method="turnover_aware",
            l2_alpha=0.01,
            turnover_penalty=0.0,
            factor_turnover_penalty=0.0,
        ),
        prev_weights=prev_w,
    )
    sticky_fit = fit_factor_combiner(
        factor_matrices=factor_mats,
        demeaned_labels=labels,
        universe_mask=mask,
        config=CombinerConfig(
            method="turnover_aware",
            l2_alpha=0.01,
            turnover_penalty=0.008,
            factor_turnover_penalty=0.02,
        ),
        prev_weights=prev_w,
    )
    dist_free = sum(abs(free_fit.factor_weights[k] - prev_w[k]) for k in prev_w)
    dist_sticky = sum(abs(sticky_fit.factor_weights[k] - prev_w[k]) for k in prev_w)
    assert dist_sticky < dist_free


def test_purged_walk_forward_enforces_purge_embargo_isolation_and_zero_future_leakage(
    tmp_path: Path,
) -> None:
    from alphagpt_binance.factors import get_seed_factor
    from alphagpt_binance.research.combiners import CombinerConfig
    from alphagpt_binance.research.holdout import SealedHoldoutPolicy
    from alphagpt_binance.research.walk_forward import (
        ResearchConfig,
        WalkForwardConfig,
        build_purged_walk_forward_folds,
        run_purged_walk_forward,
    )

    # Validation rejects purge < label horizon or embargo outside [24, 72] hours.
    with pytest.raises(ValueError, match="embargo_hours"):
        WalkForwardConfig(purge_hours=24, embargo_hours=12)
    with pytest.raises(ValueError, match="embargo_hours"):
        WalkForwardConfig(purge_hours=24, embargo_hours=96)
    with pytest.raises(ValueError, match="purge_hours"):
        ResearchConfig(
            walk_forward=WalkForwardConfig(purge_hours=12, embargo_hours=24),
            combiner=CombinerConfig(label_horizon_hours=24),
        )

    # 18-month synthetic dataset: 6m train + 6m OOS (2 quarters) + 6m Sealed Holdout
    start_dt = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    store_clean = _populate_multi_year_store(tmp_path / "store_clean", start_utc=start_dt, days=548)
    wf_cfg = WalkForwardConfig(
        train_window_months=6,
        test_window_months=3,
        window_mode="expanding",
        purge_hours=24,
        embargo_hours=48,
    )
    res_cfg = ResearchConfig(
        walk_forward=wf_cfg,
        combiner=CombinerConfig(method="ridge", label_horizon_hours=24, l2_alpha=0.5),
        holdout=SealedHoldoutPolicy(holdout_months=6, allow_final_unlock=False),
        rebalance_cadence_hours=4,
        use_dynamic_universe=False,
    )
    factors = (
        get_seed_factor("momentum_24h"),
        get_seed_factor("reversal_4h"),
        get_seed_factor("funding_carry_24h"),
        get_seed_factor("oi_growth_24h"),
    )

    wf_clean = run_purged_walk_forward(store_clean, res_cfg, factor_specs=factors)
    assert len(wf_clean.folds) >= 2
    assert wf_clean.backtest.reconciliation.in_sync is True

    # Verify strict Purge + Embargo separation on every fold
    for fold in wf_clean.folds:
        gap_hours = (fold.spec.test_start_ms - fold.spec.train_end_ms) / HOUR_MS
        assert gap_hours >= wf_cfg.purge_hours + wf_cfg.embargo_hours
        assert (
            fold.spec.max_train_label_end_ms
            <= fold.spec.test_start_ms - wf_cfg.embargo_hours * HOUR_MS
        )

    # Verify adjacent folds are contiguous and compound equity continuously with real switch costs
    assert wf_clean.folds[1].spec.test_start_ms == wf_clean.folds[0].spec.test_end_ms + HOUR_MS
    assert abs(wf_clean.folds[1].equity_start - wf_clean.folds[0].equity_end) < 1e-9
    assert wf_clean.backtest.metrics.total_fees > 0.0
    assert wf_clean.backtest.metrics.total_slippage_cost > 0.0
    assert wf_clean.folds[1].transition_turnover > 0.0
    assert wf_clean.folds[1].transition_fees > 0.0
    assert wf_clean.folds[1].transition_slippage > 0.0

    # Zero-leakage mutation proof: wildly corrupt prices AFTER Fold 0's max_train_label_end_ms
    # (i.e. inside the embargo gap AND Fold 0's test window). Fold 0's fitted weights and
    # standardization parameters MUST remain bit-for-bit identical!
    store_mutated = _populate_multi_year_store(
        tmp_path / "store_mutated", start_utc=start_dt, days=548
    )
    cutoff_ms = wf_clean.folds[0].spec.max_train_label_end_ms
    with store_mutated.transaction() as tx:
        for sym in store_mutated.list_symbols():
            bars = store_mutated.read_bars_1h(sym)
            funding = store_mutated.read_funding_rates(sym)
            future_mask = bars["decision_bar_ms"] > cutoff_ms
            bars.loc[
                future_mask,
                [
                    "open",
                    "high",
                    "low",
                    "close",
                    "mark_open",
                    "mark_high",
                    "mark_low",
                    "mark_close",
                ],
            ] *= 5.0
            tx.prepare_symbol_partitions(symbol=sym, bars_frame=bars, funding_frame=funding)
        tx.commit()

    wf_mutated = run_purged_walk_forward(store_mutated, res_cfg, factor_specs=factors)
    assert wf_mutated.folds[0].fit.factor_weights == wf_clean.folds[0].fit.factor_weights
    assert wf_mutated.folds[0].fit.scaler_means == wf_clean.folds[0].fit.scaler_means
    assert wf_mutated.folds[0].fit.scaler_stds == wf_clean.folds[0].fit.scaler_stds
    assert wf_mutated.folds[0].fit.factor_icir == wf_clean.folds[0].fit.factor_icir

    # Rolling window mode advances train_start_ms across folds while expanding keeps it anchored.
    rolling_folds = build_purged_walk_forward_folds(
        wf_clean.panel_bars_ms,
        WalkForwardConfig(
            train_window_months=6,
            test_window_months=3,
            window_mode="rolling",
            purge_hours=24,
            embargo_hours=48,
        ),
        label_horizon_hours=24,
    )
    assert len(rolling_folds) >= 2
    assert rolling_folds[1].train_start_ms > rolling_folds[0].train_start_ms

    # Direct run_purged_walk_forward with final holdout unlock also enforces one-shot consumption.
    unlock_cfg = ResearchConfig(
        walk_forward=wf_cfg,
        combiner=CombinerConfig(method="ridge", label_horizon_hours=24, l2_alpha=0.5),
        holdout=SealedHoldoutPolicy(holdout_months=6, allow_final_unlock=True),
        rebalance_cadence_hours=4,
        use_dynamic_universe=False,
    )
    wf_unlock = run_purged_walk_forward(store_clean, unlock_cfg, factor_specs=factors)
    assert len(wf_unlock.folds) == 1
    with pytest.raises(SealedHoldoutViolationError, match="already been consumed"):
        run_purged_walk_forward(store_clean, unlock_cfg, factor_specs=factors)


def test_baseline_suite_runs_all_four_entries_on_identical_oos_window(tmp_path: Path) -> None:
    from alphagpt_binance.data import UniverseConfig
    from alphagpt_binance.execution.broker import CostModelConfig
    from alphagpt_binance.factors import get_seed_factors
    from alphagpt_binance.portfolio import RiskEnvelopeConfig
    from alphagpt_binance.research.baselines import BASELINE_NAMES, run_baseline_suite
    from alphagpt_binance.research.walk_forward import load_research_market_context

    store = _populate_multi_year_store(
        tmp_path / "store_baselines",
        start_utc=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
        days=20,
    )
    seed_factors = get_seed_factors()
    ctx = load_research_market_context(
        store,
        factor_specs=seed_factors,
        universe_config=UniverseConfig(),
        use_dynamic_universe=False,
        start_utc=None,
        end_utc=None,
    )
    oos_start_idx = 200
    oos_end_idx = int(ctx.panel.decision_bars_ms.size) - 1
    expected_bars = ctx.panel.decision_bars_ms[oos_start_idx : oos_end_idx + 1]

    baselines = run_baseline_suite(
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=10_000.0,
        cost_model=CostModelConfig(taker_fee_rate=0.0005, base_slippage_bps=1.0),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.35,
            target_annual_volatility=None,
        ),
        rebalance_cadence_hours=4,
    )

    assert tuple(baselines.keys()) == BASELINE_NAMES
    for name, res in baselines.items():
        assert res.name == name
        assert res.backtest.reconciliation.in_sync is True
        actual_bars = res.backtest.equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(actual_bars, expected_bars)
        assert res.backtest.metrics.total_fills > 0

    # BTC buy-and-hold enters once and holds (rebalance_count == 1) with real funding & fees
    btc_res = baselines["btc_buy_and_hold"].backtest
    assert btc_res.metrics.rebalance_count == 1
    assert btc_res.metrics.total_fills == 1
    assert len(btc_res.funding_events) > 0


def test_dsr_and_breakdowns_satisfy_statistical_and_accounting_invariants() -> None:
    from alphagpt_binance.research.diagnostics import (
        compute_bull_bear_regime_breakdown,
        compute_deflated_sharpe_ratio,
        compute_yearly_breakdown,
    )

    rng = np.random.default_rng(7)
    # 365 daily returns standardized to exact daily mean=0.0015, std=0.01 (annualized Sharpe ~2.87)
    raw_noise = rng.normal(0.0, 1.0, size=365)
    raw_noise = (raw_noise - float(np.mean(raw_noise))) / float(np.std(raw_noise, ddof=1))
    daily_rets = 0.0015 + 0.01 * raw_noise

    dsr_1 = compute_deflated_sharpe_ratio(daily_rets, n_trials=1)
    dsr_50 = compute_deflated_sharpe_ratio(daily_rets, n_trials=50)
    dsr_500 = compute_deflated_sharpe_ratio(daily_rets, n_trials=500)

    assert dsr_1.expected_max_sharpe_null == 0.0
    assert 0.90 < dsr_1.dsr_probability <= 1.0
    assert (
        dsr_1.expected_max_sharpe_null
        < dsr_50.expected_max_sharpe_null
        < dsr_500.expected_max_sharpe_null
    )
    assert dsr_1.dsr_probability > dsr_50.dsr_probability > dsr_500.dsr_probability

    # Negative-skewed crash tail reduces DSR vs mirrored positive-skew returns of same mean/std
    skewed_neg = daily_rets.copy()
    skewed_neg[10] -= 0.12
    skewed_neg[20] += 0.02
    skewed_pos = np.mean(skewed_neg) + (np.mean(skewed_neg) - skewed_neg)
    dsr_neg = compute_deflated_sharpe_ratio(skewed_neg, n_trials=20)
    dsr_pos = compute_deflated_sharpe_ratio(skewed_pos, n_trials=20)
    assert dsr_neg.skewness < 0.0
    assert dsr_pos.skewness > 0.0
    assert dsr_neg.dsr_probability < dsr_pos.dsr_probability

    # Yearly breakdown across 2024 and 2025 + Bull/Bear regime breakdown
    start_ms = int(datetime(2024, 11, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    n_bars = 120 * 24  # crosses 2024 -> 2025 boundary
    bars_ms = start_ms + np.arange(1, n_bars + 1, dtype=np.int64) * HOUR_MS
    # Rising first half (bull), falling second half (bear)
    t_arr = np.arange(n_bars, dtype=np.float64)
    btc_px = 50_000.0 * np.exp(0.30 * np.sin(math.pi * t_arr / n_bars))
    # Include an explicit bar-0 entry drag (-1%) to confirm bar-0 accounting is never dropped.
    eq_vals = 9_900.0 * np.exp(0.00005 * t_arr)
    eq_df = pd.DataFrame(
        {
            "decision_bar_ms": bars_ms,
            "equity": eq_vals,
            "drawdown": np.zeros(n_bars, dtype=np.float64),
            "bar_turnover": np.full(n_bars, 0.01, dtype=np.float64),
        }
    )
    btc_df = pd.DataFrame(
        {
            "decision_bar_ms": bars_ms,
            "equity": 10_000.0 * (btc_px / btc_px[0]),
            "drawdown": np.zeros(n_bars, dtype=np.float64),
            "bar_turnover": np.zeros(n_bars, dtype=np.float64),
        }
    )

    yearly = compute_yearly_breakdown(eq_df, btc_df, initial_equity=10_000.0)
    years = [row.year for row in yearly]
    assert years == [2024, 2025]
    assert sum(row.decision_bar_count for row in yearly) == n_bars
    # Product of (1 + year_return) across all years must match exact total return from 10_000.0
    compounded_yearly = (1.0 + yearly[0].total_return) * (1.0 + yearly[1].total_return) - 1.0
    expected_total = (float(eq_vals[-1]) / 10_000.0) - 1.0
    assert abs(compounded_yearly - expected_total) < 1e-10

    regimes = compute_bull_bear_regime_breakdown(
        eq_df,
        reference_prices=btc_px,
        reference_bars_ms=bars_ms,
        lookback_bars=24 * 14,
        initial_equity=10_000.0,
    )
    regime_names = {row.regime for row in regimes}
    assert {"bull", "bear"}.issubset(regime_names)
    assert sum(row.decision_bar_count for row in regimes) == n_bars
    compounded_regimes = 1.0
    for r in regimes:
        compounded_regimes *= 1.0 + r.compounded_return
    assert abs((compounded_regimes - 1.0) - expected_total) < 1e-10


def test_research_cli_end_to_end_multi_year_reproducible_report_and_holdout_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    import pyarrow.parquet as pq

    from alphagpt_binance.cli.main import RuntimeContext, run_cli
    from alphagpt_binance.runtime import HttpResponse, InMemoryHttpTransport

    monkeypatch.chdir(tmp_path)

    # 30-month synthetic dataset (2023-07-01 .. 2026-01-01):
    # 12m train + 12m OOS across two UTC years (2024 & 2025) + 6m Sealed Holdout.
    store_dir = tmp_path / "store_multi_year"
    _populate_multi_year_store(
        store_dir,
        start_utc=datetime(2023, 7, 1, 0, 0, tzinfo=UTC),
        days=915,
    )

    def _ctx() -> RuntimeContext:
        return RuntimeContext(
            clock=ManualClock(datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            http=InMemoryHttpTransport(
                lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
            ),
        )

    out_a = tmp_path / "research_out_a"
    out_b = tmp_path / "research_out_b"
    base_argv = [
        "research",
        "--store",
        str(store_dir),
        "--combiner",
        "turnover_aware",
        "--seed-factors",
        "momentum_24h,momentum_72h,reversal_4h,funding_carry_24h,oi_growth_24h",
        "--train-months",
        "12",
        "--test-months",
        "3",
        "--label-horizon-hours",
        "24",
        "--purge-hours",
        "24",
        "--embargo-hours",
        "48",
        "--holdout-months",
        "6",
        "--cadence-hours",
        "4",
        "--max-single-exposure",
        "0.35",
        "--min-listing-days",
        "10",
        "--volume-lookback-days",
        "10",
        "--json",
    ]

    stdout_a, stderr_a = io.StringIO(), io.StringIO()
    code_a = run_cli(
        [*base_argv, "--output-dir", str(out_a)],
        context=_ctx(),
        stdout=stdout_a,
        stderr=stderr_a,
    )
    assert code_a == 0, stderr_a.getvalue()
    assert stderr_a.getvalue() == ""

    stdout_b, stderr_b = io.StringIO(), io.StringIO()
    code_b = run_cli(
        [*base_argv, "--output-dir", str(out_b)],
        context=_ctx(),
        stdout=stdout_b,
        stderr=stderr_b,
    )
    assert code_b == 0, stderr_b.getvalue()

    payload_a = json.loads(stdout_a.getvalue())
    payload_b = json.loads(stdout_b.getvalue())
    assert payload_a["protocol"]["mode"] == "sealed_development"
    assert payload_a["candidate"]["metrics"] == payload_b["candidate"]["metrics"]
    assert payload_a["baselines"] == payload_b["baselines"]
    assert payload_a["dsr"] == payload_b["dsr"]
    assert payload_a["cost_stress"] == payload_b["cost_stress"]
    assert payload_a["cadence_comparison"] == payload_b["cadence_comparison"]

    # Verify all 4 mandatory Baseline Suite entries, 2+ OOS years, and dynamic Universe execution
    assert set(payload_a["baselines"].keys()) == {
        "btc_buy_and_hold",
        "equal_weight_funding_carry",
        "cross_sectional_momentum",
        "equal_weight_seed_factors",
    }
    assert sorted(float(k) for k in payload_a["cost_stress"]) == [1.5, 2.0]
    assert sorted(int(k) for k in payload_a["cadence_comparison"]) == [1, 4, 8]
    oos_years = [int(row["year"]) for row in payload_a["yearly_breakdown"]]
    assert {2024, 2025}.issubset(set(oos_years))
    assert len(payload_a["regime_breakdown"]) >= 2
    assert len(payload_a["factor_attribution"]) == 5

    # Verify complete offline artifact package and bit-for-bit reproducibility
    expected_files = (
        "report.md",
        "metrics.json",
        "equity_curve.parquet",
        "baseline_equity_curves.parquet",
        "factor_attribution.parquet",
        "walk_forward_folds.parquet",
        "locked_portfolio.json",
    )
    for fname in expected_files:
        assert (out_a / fname).is_file(), f"Missing {fname}"
        assert (out_b / fname).is_file(), f"Missing {fname}"

    report_a = (out_a / "report.md").read_text(encoding="utf-8")
    report_b = (out_b / "report.md").read_text(encoding="utf-8")
    assert report_a == report_b
    for required_heading in (
        "Baseline Suite",
        "Purged Walk-Forward",
        "Deflated Sharpe Ratio",
        "Cost Stress",
        "Decision Bar Cadence",
        "Yearly Breakdown",
        "Regime Breakdown",
        "Factor Marginal",
        "Sealed Holdout",
    ):
        assert required_heading in report_a, f"Missing report section: {required_heading}"

    eq_a = pq.read_table(out_a / "equity_curve.parquet").to_pandas()
    eq_b = pq.read_table(out_b / "equity_curve.parquet").to_pandas()
    pd.testing.assert_frame_equal(eq_a, eq_b)
    # Sealed Holdout bars (>= 2025-07-01T00:00:00Z) must NEVER appear in development OOS output.
    holdout_start_ms = int(datetime(2025, 7, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    assert int(eq_a["decision_bar_ms"].max()) < holdout_start_ms

    # Omitting --output-dir automatically exports the artifact package and prints full text digest.
    text_argv = [arg for arg in base_argv if arg != "--json"]
    stdout_auto, stderr_auto = io.StringIO(), io.StringIO()
    code_auto = run_cli(text_argv, context=_ctx(), stdout=stdout_auto, stderr=stderr_auto)
    assert code_auto == 0, stderr_auto.getvalue()
    auto_text = stdout_auto.getvalue()
    assert "Equal-Weight Funding Carry" in auto_text
    assert "Cross-Sectional Momentum" in auto_text
    assert "Cost Stress:" in auto_text
    assert "Cadence Comparison:" in auto_text
    auto_dirs = list((tmp_path / "artifacts" / "research").iterdir())
    assert len(auto_dirs) == 1
    assert (auto_dirs[0] / "report.md").is_file()

    # Explicit request overlapping Sealed Holdout without unlock must fail cleanly
    err_blocked = io.StringIO()
    code_blocked = run_cli(
        [*base_argv, "--end", "2025-11-01"],
        context=_ctx(),
        stdout=io.StringIO(),
        stderr=err_blocked,
    )
    assert code_blocked == 1
    assert "Sealed Holdout" in err_blocked.getvalue()

    # Explicit one-shot final unlock succeeds once, records protocol hashes, then blocks reuse
    # EVEN if caller passes a different --holdout-registry path (canonical store ledger enforces).
    registry = tmp_path / "sealed_registry.json"
    out_final = tmp_path / "research_final"
    stdout_f, stderr_f = io.StringIO(), io.StringIO()
    code_f = run_cli(
        [
            *base_argv,
            "--unlock-sealed-holdout",
            "--holdout-registry",
            str(registry),
            "--output-dir",
            str(out_final),
        ],
        context=_ctx(),
        stdout=stdout_f,
        stderr=stderr_f,
    )
    assert code_f == 0, stderr_f.getvalue()
    final_payload = json.loads(stdout_f.getvalue())
    assert final_payload["protocol"]["mode"] == "final_holdout_unlock"
    assert len(final_payload["protocol"]["protocol_hash"]) == 64
    final_eq = pq.read_table(out_final / "equity_curve.parquet").to_pandas()
    assert int(final_eq["decision_bar_ms"].min()) >= holdout_start_ms

    # Second attempt (even with a brand-new registry path!) must be rejected by canonical ledger.
    err_reuse = io.StringIO()
    code_reuse = run_cli(
        [
            *base_argv,
            "--unlock-sealed-holdout",
            "--holdout-registry",
            str(tmp_path / "bypass_attempt_registry.json"),
        ],
        context=_ctx(),
        stdout=io.StringIO(),
        stderr=err_reuse,
    )
    assert code_reuse == 1
    assert "already been consumed" in err_reuse.getvalue()
