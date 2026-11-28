"""Synthetic-market accounting conservation tests at the unified Broker seam."""

from __future__ import annotations

import math

import pytest

from alphagpt_binance.data.models import ContractSpec, MarginBracket
from alphagpt_binance.execution import (
    BacktestBroker,
    BacktestBrokerConfig,
    BarMarketState,
    Broker,
    CostModelConfig,
    ExecutionError,
    FundingSettlementInput,
    compute_dynamic_slippage_frac,
    compute_maintenance_margin,
    quantize_step_size,
)
from alphagpt_binance.factors import parse_factor
from alphagpt_binance.factors.ast import FactorSpec
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorPortfolioEngine,
    FactorWeight,
    RiskEnvelopeConfig,
)

HOUR_MS = 3_600_000


def _spec(
    symbol: str,
    *,
    step_size: float = 0.001,
    min_qty: float = 0.001,
    min_notional: float = 5.0,
    maint_margin_percent: float = 2.5,
    funding_interval_hours: int = 8,
) -> ContractSpec:
    return ContractSpec(
        symbol=symbol,
        pair=symbol,
        contract_type="PERPETUAL",
        status="TRADING",
        base_asset=symbol.removesuffix("USDT"),
        quote_asset="USDT",
        margin_asset="USDT",
        onboard_date_ms=0,
        delivery_date_ms=4_133_404_800_000,
        price_precision=2,
        quantity_precision=3,
        tick_size=0.01,
        step_size=step_size,
        min_qty=min_qty,
        min_notional=min_notional,
        maint_margin_percent=maint_margin_percent,
        required_margin_percent=5.0,
        funding_interval_hours=funding_interval_hours,
        metadata_source="test",
        synced_at_ms=0,
    )


def _bar(
    decision_bar_ms: int,
    price: float,
    *,
    high: float | None = None,
    low: float | None = None,
    quote_volume: float = 10_000_000.0,
    mark_close: float | None = None,
    mark_high: float | None = None,
    mark_low: float | None = None,
) -> BarMarketState:
    mc = price if mark_close is None else mark_close
    return BarMarketState(
        decision_bar_ms=decision_bar_ms,
        open_time_ms=decision_bar_ms - HOUR_MS,
        close=price,
        high=price if high is None else high,
        low=price if low is None else low,
        quote_volume=quote_volume,
        mark_close=mc,
        mark_high=mc if mark_high is None else mark_high,
        mark_low=mc if mark_low is None else mark_low,
    )


def _zero_cost_config() -> CostModelConfig:
    return CostModelConfig(
        taker_fee_rate=0.0,
        base_slippage_bps=0.0,
        volatility_slippage_coeff=0.0,
        liquidity_slippage_coeff=0.0,
    )


def test_backtest_broker_implements_unified_broker_protocol_and_compounding_long_short_pnl() -> (
    None
):
    specs = {"BTCUSDT": _spec("BTCUSDT"), "ETHUSDT": _spec("ETHUSDT")}
    broker = BacktestBroker(
        specs=specs,
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=_zero_cost_config()),
    )
    assert isinstance(broker, Broker)
    assert set(broker.get_contract_specs()) == {"BTCUSDT", "ETHUSDT"}

    # Bar 1: BTC=100, ETH=100; go +1.0x long BTC (qty=100) and -0.5x short ETH (qty=-50).
    assert (
        broker.advance_bar(
            HOUR_MS, {"BTCUSDT": _bar(HOUR_MS, 100.0), "ETHUSDT": _bar(HOUR_MS, 100.0)}
        )
        is None
    )
    res1 = broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 1.0, "ETHUSDT": -0.5})
    assert len(res1.fills) == 2
    assert broker.get_positions()["BTCUSDT"].quantity == pytest.approx(100.0, abs=1e-12)
    assert broker.get_positions()["ETHUSDT"].quantity == pytest.approx(-50.0, abs=1e-12)

    # Bar 2: BTC rises +10% (110) -> +1000 uPnL; ETH drops -10% (90) -> +500 uPnL; equity = 11,500.
    assert (
        broker.advance_bar(
            2 * HOUR_MS,
            {"BTCUSDT": _bar(2 * HOUR_MS, 110.0), "ETHUSDT": _bar(2 * HOUR_MS, 90.0)},
        )
        is None
    )
    snap2 = broker.get_account_snapshot()
    assert snap2.equity == pytest.approx(11_500.0, abs=1e-9)
    assert snap2.unrealized_pnl == pytest.approx(1_500.0, abs=1e-9)
    assert broker.reconcile().in_sync is True

    # Compounding: +1.0x BTC at equity 11,500 & price 110 -> floor(11500/110) = 104.545.
    broker.execute_target_exposures(2 * HOUR_MS, {"BTCUSDT": 1.0, "ETHUSDT": 0.0})
    expected_btc_qty = quantize_step_size(11_500.0 / 110.0, 0.001)
    assert broker.get_positions()["BTCUSDT"].quantity == pytest.approx(expected_btc_qty, abs=1e-12)
    assert "ETHUSDT" not in broker.get_positions()

    # Bar 3: BTC rises from 110 to 121 (+10%) -> compounded PnL = expected_btc_qty * 11.
    assert (
        broker.advance_bar(
            3 * HOUR_MS,
            {"BTCUSDT": _bar(3 * HOUR_MS, 121.0), "ETHUSDT": _bar(3 * HOUR_MS, 90.0)},
        )
        is None
    )
    expected_final_equity = 11_500.0 + expected_btc_qty * 11.0
    assert broker.get_account_snapshot().equity == pytest.approx(expected_final_equity, abs=1e-9)
    assert broker.reconcile().in_sync is True


def test_funding_settlement_signs_and_multi_schedule_8h_4h_1h_accounting() -> None:
    specs = {
        "BTCUSDT": _spec("BTCUSDT", funding_interval_hours=8),
        "ETHUSDT": _spec("ETHUSDT", funding_interval_hours=4),
        "SOLUSDT": _spec("SOLUSDT", funding_interval_hours=1),
    }
    broker = BacktestBroker(
        specs=specs,
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=_zero_cost_config()),
    )

    t0 = 0
    prices0 = {s: _bar(t0, 100.0) for s in specs}
    broker.advance_bar(t0, prices0)
    # Long BTC (+0.5x = +50 qty), Short ETH (-0.5x = -50 qty), Long SOL (+0.2x = +20 qty)
    broker.execute_target_exposures(t0, {"BTCUSDT": 0.5, "ETHUSDT": -0.5, "SOLUSDT": 0.2})

    # Across 8 hours at constant mark_price=100:
    # - SOL (1h x8, rate -0.0005): long receives +20*100*0.0005 = +1.0/h -> +8.0
    # - ETH (4h x2, rate +0.001): short receives +50*100*0.001 = +5.0/4h -> +10.0
    # - BTC (8h x1, rate +0.002): long pays -50*100*0.002 = -10.0 once -> -10.0
    # Net funding = +8.0 + 10.0 - 10.0 = +8.0 -> equity = 10,008.0
    for h in range(1, 9):
        t = h * HOUR_MS
        broker.advance_bar(t, {s: _bar(t, 100.0, mark_close=100.0) for s in specs})
        due: list[FundingSettlementInput] = [
            FundingSettlementInput(
                funding_time_ms=t,
                symbol="SOLUSDT",
                funding_rate=-0.0005,
                funding_interval_hours=1,
                mark_price=100.0,
            )
        ]
        if h % 4 == 0:
            due.append(
                FundingSettlementInput(
                    funding_time_ms=t,
                    symbol="ETHUSDT",
                    funding_rate=0.001,
                    funding_interval_hours=4,
                    mark_price=100.0,
                )
            )
        if h % 8 == 0:
            due.append(
                FundingSettlementInput(
                    funding_time_ms=t,
                    symbol="BTCUSDT",
                    funding_rate=0.002,
                    funding_interval_hours=8,
                    mark_price=100.0,
                )
            )
        events = broker.settle_funding(t, due)
        assert len(events) == len(due)
        # Re-submitting identical funding_time_ms must be idempotent (zero duplicate cash flows).
        assert broker.settle_funding(t, due) == ()

    snap = broker.get_account_snapshot()
    assert snap.cumulative_funding_pnl == pytest.approx(8.0, abs=1e-9)
    assert snap.equity == pytest.approx(10_008.0, abs=1e-9)
    assert len(broker.funding_events) == 8 + 2 + 1
    assert broker.reconcile().in_sync is True


def test_reversal_bilateral_fees_and_volatility_liquidity_dynamic_slippage_conservation() -> None:
    cost_cfg = CostModelConfig(
        taker_fee_rate=0.0005,
        base_slippage_bps=1.0,
        volatility_slippage_coeff=0.05,
        liquidity_slippage_coeff=0.02,
    )

    # Monotonicity checks on dynamic slippage model
    calm_liquid = compute_dynamic_slippage_frac(
        order_notional=10_000.0,
        bar_high=100.5,
        bar_low=99.5,
        bar_close=100.0,
        bar_quote_volume=50_000_000.0,
        cost_model=cost_cfg,
    )
    volatile_liquid = compute_dynamic_slippage_frac(
        order_notional=10_000.0,
        bar_high=106.0,
        bar_low=94.0,
        bar_close=100.0,
        bar_quote_volume=50_000_000.0,
        cost_model=cost_cfg,
    )
    calm_illiquid = compute_dynamic_slippage_frac(
        order_notional=10_000.0,
        bar_high=100.5,
        bar_low=99.5,
        bar_close=100.0,
        bar_quote_volume=200_000.0,
        cost_model=cost_cfg,
    )
    assert volatile_liquid > calm_liquid > 0.0
    assert calm_illiquid > calm_liquid > 0.0

    # Full reversal accounting conservation: Long +0.5x -> Short -0.5x at constant price 100
    broker = BacktestBroker(
        specs={"BTCUSDT": _spec("BTCUSDT")},
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=cost_cfg),
    )
    b1 = _bar(HOUR_MS, 100.0, high=102.0, low=98.0, quote_volume=5_000_000.0)
    broker.advance_bar(HOUR_MS, {"BTCUSDT": b1})
    res_open = broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 0.5})
    assert len(res_open.fills) == 1
    eq_after_open = broker.get_account_snapshot().equity
    assert eq_after_open == pytest.approx(
        10_000.0 - res_open.fills[0].fee - res_open.fills[0].slippage_cost, abs=1e-9
    )

    # Reverse from Long to Short at Bar 2 (price=100): must emit close leg (reduce_only=True)
    # and open leg (reduce_only=False), charging bilateral fees + slippage with exact conservation!
    b2 = _bar(2 * HOUR_MS, 100.0, high=102.0, low=98.0, quote_volume=5_000_000.0)
    broker.advance_bar(2 * HOUR_MS, {"BTCUSDT": b2})
    eq_before_flip = broker.get_account_snapshot().equity
    res_flip = broker.execute_target_exposures(2 * HOUR_MS, {"BTCUSDT": -0.5})

    assert len(res_flip.fills) == 2
    close_fill, open_fill = res_flip.fills
    assert close_fill.side == "SELL" and close_fill.reduce_only is True
    assert open_fill.side == "SELL" and open_fill.reduce_only is False
    assert close_fill.fee > 0.0 and open_fill.fee > 0.0
    assert close_fill.slippage_cost > 0.0 and open_fill.slippage_cost > 0.0

    eq_after_flip = broker.get_account_snapshot().equity
    flip_fees = close_fill.fee + open_fill.fee
    flip_slip = close_fill.slippage_cost + open_fill.slippage_cost
    assert eq_before_flip - eq_after_flip == pytest.approx(flip_fees + flip_slip, abs=1e-9)
    assert broker.reconcile().in_sync is True


def test_step_size_min_qty_and_min_notional_rounding_with_reduce_only_close_exemption() -> None:
    spec = _spec("ALTUSDT", step_size=0.1, min_qty=0.1, min_notional=20.0)
    broker = BacktestBroker(
        specs={"ALTUSDT": spec},
        config=BacktestBrokerConfig(initial_equity=1_000.0, cost_model=_zero_cost_config()),
    )
    broker.advance_bar(HOUR_MS, {"ALTUSDT": _bar(HOUR_MS, 10.0)})

    # Target exposure 0.015 -> $15 notional < min_notional ($20) -> skipped!
    res_skip = broker.execute_target_exposures(HOUR_MS, {"ALTUSDT": 0.015})
    assert res_skip.fills == ()
    assert "ALTUSDT" in res_skip.skipped_min_notional

    # Target exposure 0.037 -> $37 -> raw qty 3.7 -> quantized cleanly to 3.7 (step 0.1).
    # Target exposure 0.0376 -> raw qty 3.76 -> quantized DOWN to 3.7.
    res_open = broker.execute_target_exposures(HOUR_MS, {"ALTUSDT": 0.0376})
    assert len(res_open.fills) == 1
    assert res_open.fills[0].quantity == pytest.approx(3.7, abs=1e-12)

    # Price crashes to $2 so open notional is $7.4 (< min_notional=$20).
    # Full close (target=0.0) uses reduce_only=True and succeeds below min_notional.
    broker.advance_bar(2 * HOUR_MS, {"ALTUSDT": _bar(2 * HOUR_MS, 2.0)})
    res_close = broker.execute_target_exposures(2 * HOUR_MS, {"ALTUSDT": 0.0})
    assert len(res_close.fills) == 1
    assert res_close.fills[0].reduce_only is True
    assert res_close.fills[0].quantity == pytest.approx(3.7, abs=1e-12)
    assert broker.get_positions() == {}
    assert broker.reconcile().in_sync is True


def test_mark_price_wick_triggers_absorbing_liquidation_with_tiered_maintenance_margin() -> None:
    brackets = {
        "BTCUSDT": (
            MarginBracket(
                symbol="BTCUSDT",
                bracket=1,
                initial_leverage=20,
                notional_floor=0.0,
                notional_cap=50_000.0,
                maint_margin_ratio=0.005,
                cum=0.0,
                bracket_source="test",
                synced_at_ms=0,
            ),
            MarginBracket(
                symbol="BTCUSDT",
                bracket=2,
                initial_leverage=10,
                notional_floor=50_000.0,
                notional_cap=250_000.0,
                maint_margin_ratio=0.02,
                cum=750.0,
                bracket_source="test",
                synced_at_ms=0,
            ),
        )
    }
    # Verify tiered MM formula directly: at notional $80,000 -> tier 2: 80000*0.02 - 750 = 850.
    assert compute_maintenance_margin(80_000.0, brackets["BTCUSDT"]) == pytest.approx(
        850.0, abs=1e-9
    )

    broker = BacktestBroker(
        specs={"BTCUSDT": _spec("BTCUSDT")},
        brackets=brackets,
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=_zero_cost_config()),
    )
    broker.advance_bar(HOUR_MS, {"BTCUSDT": _bar(HOUR_MS, 100.0)})
    # Open 8.0x long BTC ($80,000 notional = 800 qty)
    broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 8.0})

    # Bar 2: mark_close recovers to 100, BUT intra-bar mark_low wicks to 88.0:
    # Worst uPnL = 800 * (88 - 100) = -9,600 -> worst equity = 400.
    # Worst notional = 800 * 88 = 70,400 -> tier 2 MM = 70,400 * 0.02 - 750 = 658.
    # Since 400 <= 658 -> absorbing liquidation MUST trigger!
    liq = broker.advance_bar(
        2 * HOUR_MS,
        {
            "BTCUSDT": _bar(
                2 * HOUR_MS,
                100.0,
                mark_close=100.0,
                mark_high=101.0,
                mark_low=88.0,
            )
        },
    )
    assert liq is not None
    assert liq.equity_at_trigger == pytest.approx(400.0, abs=1e-9)
    assert liq.maintenance_margin_at_trigger == pytest.approx(658.0, abs=1e-9)

    snap = broker.get_account_snapshot()
    assert snap.liquidated is True
    assert snap.liquidation_count == 1
    assert snap.equity == 0.0
    assert broker.get_positions() == {}

    # Absorbing state: subsequent bars & orders cannot resurrect the account.
    assert broker.advance_bar(3 * HOUR_MS, {"BTCUSDT": _bar(3 * HOUR_MS, 150.0)}) is None
    res_after = broker.execute_target_exposures(3 * HOUR_MS, {"BTCUSDT": 1.0})
    assert res_after.fills == ()
    assert broker.get_account_snapshot().equity == 0.0
    assert broker.get_account_snapshot().liquidation_count == 1


def test_integrated_portfolio_engine_and_backtest_broker_drawdown_brake_and_no_trade_band() -> None:
    symbols = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")
    specs = {s: _spec(s) for s in symbols}
    cfg = FactorPortfolioConfig(
        name="integrated_broker_test",
        factors=(
            FactorWeight(
                factor=FactorSpec(
                    name="sig",
                    category="trend_momentum",
                    expr=parse_factor("close"),
                    description="Synthetic signal",
                ),
                weight=1.0,
            ),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.6,
            max_gross_leverage=2.0,
            max_single_exposure=0.40,
            max_net_exposure=0.05,
            no_trade_band=0.05,
            target_annual_volatility=None,
            drawdown_half_threshold=0.15,
            drawdown_kill_threshold=0.25,
            score_normalization="none",
            score_clip=None,
        ),
    )
    engine = FactorPortfolioEngine(cfg)
    broker = BacktestBroker(
        specs=specs,
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=_zero_cost_config()),
    )
    mask = {s: True for s in symbols}
    base_sig = {"sig": {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -1.0, "DUSDT": -1.0}}

    def _current_exposures() -> dict[str, float]:
        snap = broker.get_account_snapshot()
        pos = broker.get_positions()
        if snap.equity <= 0.0:
            return {s: 0.0 for s in symbols}
        return {s: (pos[s].notional / snap.equity if s in pos else 0.0) for s in symbols}

    # Bar 1: establish +0.40, +0.40, -0.40, -0.40 (gross 1.6)
    broker.advance_bar(HOUR_MS, {s: _bar(HOUR_MS, 100.0) for s in symbols})
    d1 = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=base_sig,
        current_exposures=_current_exposures(),
        drawdown=broker.get_account_snapshot().drawdown,
    )
    broker.execute_target_exposures(HOUR_MS, d1.target_exposures)
    assert broker.get_account_snapshot().gross_leverage == pytest.approx(1.6, abs=1e-6)

    # Bar 2: tiny signal perturbation -> No-Trade Band suppresses ALL fills!
    broker.advance_bar(2 * HOUR_MS, {s: _bar(2 * HOUR_MS, 100.0) for s in symbols})
    d2 = engine.decide_bar(
        decision_bar_ms=2 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values={"sig": {"AUSDT": 1.02, "BUSDT": 0.98, "CUSDT": -1.02, "DUSDT": -0.98}},
        current_exposures=_current_exposures(),
        drawdown=broker.get_account_snapshot().drawdown,
    )
    res2 = broker.execute_target_exposures(2 * HOUR_MS, d2.target_exposures)
    assert len(res2.fills) == 0

    # Bar 3: longs fall 10%, shorts rise 10% -> portfolio loss = 1.6 * 10% = 16% drawdown (> 15%)
    # Drawdown brake halves exposure to 0.80x gross!
    broker.advance_bar(
        3 * HOUR_MS,
        {
            "AUSDT": _bar(3 * HOUR_MS, 90.0),
            "BUSDT": _bar(3 * HOUR_MS, 90.0),
            "CUSDT": _bar(3 * HOUR_MS, 110.0),
            "DUSDT": _bar(3 * HOUR_MS, 110.0),
        },
    )
    snap3 = broker.get_account_snapshot()
    assert snap3.drawdown == pytest.approx(0.16, abs=1e-6)
    d3 = engine.decide_bar(
        decision_bar_ms=3 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=base_sig,
        current_exposures=_current_exposures(),
        drawdown=snap3.drawdown,
    )
    assert d3.drawdown_scale == 0.5
    broker.execute_target_exposures(3 * HOUR_MS, d3.target_exposures)
    assert broker.get_account_snapshot().gross_leverage == pytest.approx(0.80, abs=1e-3)

    # Bar 4: further adverse move pushes drawdown past 25% -> Kill-Switch flattens all positions!
    broker.advance_bar(
        4 * HOUR_MS,
        {
            "AUSDT": _bar(4 * HOUR_MS, 70.0),
            "BUSDT": _bar(4 * HOUR_MS, 70.0),
            "CUSDT": _bar(4 * HOUR_MS, 130.0),
            "DUSDT": _bar(4 * HOUR_MS, 130.0),
        },
    )
    snap4 = broker.get_account_snapshot()
    assert snap4.drawdown >= 0.25
    d4 = engine.decide_bar(
        decision_bar_ms=4 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=base_sig,
        current_exposures=_current_exposures(),
        drawdown=snap4.drawdown,
    )
    assert d4.kill_switch_triggered is True
    broker.execute_target_exposures(
        4 * HOUR_MS,
        d4.target_exposures,
        force_flatten_symbols=d4.force_flattened_symbols,
        reason="kill_switch",
    )
    assert broker.get_positions() == {}
    assert broker.reconcile().in_sync is True
    assert math.isfinite(broker.get_account_snapshot().equity)


def test_backtest_broker_rejects_stale_market_state_instead_of_filling_at_old_price() -> None:
    broker = BacktestBroker(
        specs={"BTCUSDT": _spec("BTCUSDT"), "ETHUSDT": _spec("ETHUSDT")},
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=_zero_cost_config()),
    )
    broker.advance_bar(
        HOUR_MS,
        {"BTCUSDT": _bar(HOUR_MS, 100.0), "ETHUSDT": _bar(HOUR_MS, 50.0)},
    )
    broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 0.5, "ETHUSDT": -0.5})

    # Bar 2: ETHUSDT is missing/halted (only BTCUSDT receives a fresh BarMarketState).
    broker.advance_bar(2 * HOUR_MS, {"BTCUSDT": _bar(2 * HOUR_MS, 105.0)})
    with pytest.raises(ExecutionError, match="fresh BarMarketState"):
        broker.execute_target_exposures(2 * HOUR_MS, {"ETHUSDT": 0.0})
