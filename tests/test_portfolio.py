"""Behavior and invariant tests for cross-sectional Factor Portfolio and Risk Envelope."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alphagpt_binance.factors import get_seed_factor, parse_factor
from alphagpt_binance.factors.ast import FactorSpec
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorPortfolioEngine,
    FactorWeight,
    MacroOffsetConfig,
    RiskEnvelopeConfig,
    compute_causal_macro_offset,
    compute_lagged_annual_volatility,
)

HOUR_MS = 3_600_000


def _make_factor(name: str, expr: str = "close") -> FactorSpec:
    return FactorSpec(
        name=name,
        category="trend_momentum",
        expr=parse_factor(expr),
        description=f"Synthetic test factor {name}",
    )


def test_missing_factor_renormalization_and_exact_score_and_exposure_attribution() -> None:
    cfg = FactorPortfolioConfig(
        name="two_factor_neutral",
        factors=(
            FactorWeight(factor=_make_factor("f_a"), weight=0.6),
            FactorWeight(factor=_make_factor("f_b"), weight=0.4),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.50,
            max_net_exposure=0.0,
            no_trade_band=0.0,
            target_annual_volatility=None,
            score_normalization="none",
            score_clip=None,
        ),
    )
    engine = FactorPortfolioEngine(cfg)
    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
    universe_mask = {sym: True for sym in symbols}

    # ETHUSDT is missing f_b (NaN); its valid weight on f_a must renormalize to 1.0.
    factor_values = {
        "f_a": {"BTCUSDT": 2.0, "ETHUSDT": 1.0, "SOLUSDT": -1.0, "XRPUSDT": -2.0},
        "f_b": {"BTCUSDT": 1.0, "ETHUSDT": math.nan, "SOLUSDT": 0.5, "XRPUSDT": -1.5},
    }

    decision = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values=factor_values,
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
    )

    # Expected composite scores with renormalization:
    # BTC: 0.6*2.0 + 0.4*1.0 = 1.6
    # ETH: (0.6/0.6)*1.0 = 1.0 (NOT 0.6!)
    # SOL: 0.6*(-1.0) + 0.4*0.5 = -0.4
    # XRP: 0.6*(-2.0) + 0.4*(-1.5) = -1.8
    expected_scores = {
        "BTCUSDT": 1.6,
        "ETHUSDT": 1.0,
        "SOLUSDT": -0.4,
        "XRPUSDT": -1.8,
    }
    for sym, expected_score in expected_scores.items():
        assert decision.attribution.composite_scores[sym] == pytest.approx(
            expected_score, abs=1e-12
        )
        reconstructed_score = sum(
            decision.attribution.factor_score_contributions[f][sym] for f in ("f_a", "f_b")
        )
        assert reconstructed_score == pytest.approx(expected_score, abs=1e-12)
        reconstructed_exposure = (
            sum(decision.attribution.factor_exposure_contributions[f][sym] for f in ("f_a", "f_b"))
            + decision.attribution.macro_offset_exposures[sym]
        )
        assert reconstructed_exposure == pytest.approx(decision.target_exposures[sym], abs=1e-12)

    assert decision.attribution.factor_score_contributions["f_b"]["ETHUSDT"] == 0.0
    assert decision.net_exposure == pytest.approx(0.0, abs=1e-12)
    assert decision.gross_leverage == pytest.approx(1.0, abs=1e-12)
    assert decision.max_single_exposure <= 0.50 + 1e-12


def test_risk_envelope_enforces_hard_single_gross_and_neutral_caps_on_skewed_cross_section() -> (
    None
):
    cfg = FactorPortfolioConfig(
        name="skewed_caps",
        factors=(
            FactorWeight(factor=_make_factor("f1"), weight=1.0),
            FactorWeight(factor=_make_factor("f2"), weight=-0.5),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=2.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.20,
            max_net_exposure=0.0,
            no_trade_band=0.0,
            target_annual_volatility=None,
        ),
    )
    engine = FactorPortfolioEngine(cfg)

    # 1 extreme positive contract vs 5 mild negatives, plus 1 contract outside Universe.
    symbols = ("AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT", "FUSDT", "OUTUSDT")
    universe_mask = {sym: sym != "OUTUSDT" for sym in symbols}
    factor_values = {
        "f1": {
            "AUSDT": 50.0,
            "BUSDT": -1.0,
            "CUSDT": -2.0,
            "DUSDT": -3.0,
            "EUSDT": -4.0,
            "FUSDT": -5.0,
            "OUTUSDT": 999.0,
        },
        "f2": {
            "AUSDT": -10.0,
            "BUSDT": 1.0,
            "CUSDT": 2.0,
            "DUSDT": 1.5,
            "EUSDT": 3.0,
            "FUSDT": 2.5,
            "OUTUSDT": -999.0,
        },
    }

    decision = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values=factor_values,
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
    )

    assert decision.target_exposures["OUTUSDT"] == 0.0
    assert decision.max_single_exposure <= 0.20 + 1e-12
    assert decision.gross_leverage <= 2.0 + 1e-12
    assert abs(decision.net_exposure) <= 1e-9

    # With only 1 long (capped at 0.20), dollar neutrality caps short sum at 0.20 too.
    assert decision.target_exposures["AUSDT"] == pytest.approx(0.20, abs=1e-12)
    assert decision.gross_leverage == pytest.approx(0.40, abs=1e-12)

    for sym in symbols:
        reconstructed = sum(
            decision.attribution.factor_exposure_contributions[f][sym] for f in ("f1", "f2")
        )
        assert reconstructed == pytest.approx(decision.target_exposures[sym], abs=1e-12)


def test_macro_offset_is_independently_ablatable_and_bounded() -> None:
    symbols = tuple(f"SYM{i}USDT" for i in range(10))
    universe_mask = {sym: True for sym in symbols}
    scores = {sym: float(i - 4.5) for i, sym in enumerate(symbols)}

    neutral_cfg = FactorPortfolioConfig(
        name="neutral",
        factors=(FactorWeight(factor=_make_factor("f1"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.5,
            max_gross_leverage=2.0,
            max_single_exposure=0.20,
            max_net_exposure=0.0,
            no_trade_band=0.0,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=False, max_net_exposure=0.25),
        ),
    )
    offset_cfg = FactorPortfolioConfig(
        name="with_macro_offset",
        factors=(FactorWeight(factor=_make_factor("f1"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.5,
            max_gross_leverage=2.0,
            max_single_exposure=0.20,
            max_net_exposure=0.0,
            no_trade_band=0.0,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=True, max_net_exposure=0.25),
        ),
    )

    neutral_decision = FactorPortfolioEngine(neutral_cfg).decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values={"f1": scores},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
        macro_offset_signal=0.80,
    )
    offset_decision = FactorPortfolioEngine(offset_cfg).decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values={"f1": scores},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
        macro_offset_signal=0.80,
    )

    assert abs(neutral_decision.net_exposure) <= 1e-9
    assert neutral_decision.macro_offset_applied == 0.0

    # Clamped to max_net_exposure=0.25 while preserving all Risk Envelope hard bounds.
    assert offset_decision.macro_offset_applied == pytest.approx(0.25, abs=1e-12)
    assert offset_decision.net_exposure == pytest.approx(0.25, abs=1e-9)
    assert offset_decision.gross_leverage <= 2.0 + 1e-12
    assert offset_decision.max_single_exposure <= 0.20 + 1e-12

    for sym in symbols:
        reconstructed = (
            offset_decision.attribution.factor_exposure_contributions["f1"][sym]
            + offset_decision.attribution.macro_offset_exposures[sym]
        )
        assert reconstructed == pytest.approx(offset_decision.target_exposures[sym], abs=1e-12)


def test_lagged_volatility_targeting_scales_gross_leverage_within_bounds() -> None:
    symbols = tuple(f"SYM{i}USDT" for i in range(10))
    universe_mask = {sym: True for sym in symbols}
    scores = {sym: float(i - 4.5) for i, sym in enumerate(symbols)}

    cfg = FactorPortfolioConfig(
        name="vol_targeted",
        factors=(FactorWeight(factor=_make_factor("f1"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.25,
            max_net_exposure=0.0,
            no_trade_band=0.0,
            target_annual_volatility=0.30,
            vol_scale_min=0.25,
            vol_scale_max=2.0,
        ),
    )
    engine = FactorPortfolioEngine(cfg)

    low_vol_decision = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values={"f1": scores},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
        lagged_annual_volatility=0.15,
    )
    high_vol_decision = engine.decide_bar(
        decision_bar_ms=2 * HOUR_MS,
        symbols=symbols,
        universe_mask=universe_mask,
        factor_values={"f1": scores},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
        lagged_annual_volatility=0.60,
    )

    assert low_vol_decision.vol_scale == pytest.approx(2.0, abs=1e-12)
    assert low_vol_decision.gross_leverage == pytest.approx(2.0, abs=1e-12)
    assert high_vol_decision.vol_scale == pytest.approx(0.5, abs=1e-12)
    assert high_vol_decision.gross_leverage == pytest.approx(0.5, abs=1e-12)


def test_no_trade_band_suppresses_small_deltas_but_never_blocks_force_flatten_or_risk_caps() -> (
    None
):
    symbols = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")
    cfg = FactorPortfolioConfig(
        name="ntb_test",
        factors=(FactorWeight(factor=_make_factor("f1"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=0.80,
            max_gross_leverage=0.80,
            max_single_exposure=0.20,
            max_net_exposure=0.05,
            no_trade_band=0.03,
            target_annual_volatility=None,
            score_normalization="none",
            score_clip=None,
        ),
    )
    engine = FactorPortfolioEngine(cfg)

    # Bar 1: establish initial balanced exposures (+0.20, +0.20, -0.20, -0.20).
    d1 = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask={sym: True for sym in symbols},
        factor_values={"f1": {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -1.0, "DUSDT": -1.0}},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
    )
    assert d1.target_exposures == pytest.approx(
        {"AUSDT": 0.20, "BUSDT": 0.20, "CUSDT": -0.20, "DUSDT": -0.20}, abs=1e-12
    )

    # Bar 2: tiny signal drift (< 0.03 per contract) -> suppressed by No-Trade Band.
    d2 = engine.decide_bar(
        decision_bar_ms=2 * HOUR_MS,
        symbols=symbols,
        universe_mask={sym: True for sym in symbols},
        factor_values={"f1": {"AUSDT": 1.05, "BUSDT": 0.95, "CUSDT": -1.05, "DUSDT": -0.95}},
        current_exposures=d1.target_exposures,
        drawdown=0.0,
    )
    assert set(d2.suppressed_symbols) == set(symbols)
    assert d2.target_exposures == pytest.approx(d1.target_exposures, abs=1e-12)

    # Bar 3: AUSDT exits via force_flatten with a small current position (0.01 < no_trade_band);
    # force_flatten MUST bypass No-Trade Band and flatten to 0.0!
    d3 = engine.decide_bar(
        decision_bar_ms=3 * HOUR_MS,
        symbols=symbols,
        universe_mask={"AUSDT": False, "BUSDT": True, "CUSDT": True, "DUSDT": True},
        factor_values={"f1": {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -0.5, "DUSDT": -0.5}},
        current_exposures={"AUSDT": 0.01, "BUSDT": 0.20, "CUSDT": -0.10, "DUSDT": -0.10},
        drawdown=0.0,
        force_flatten_symbols=("AUSDT",),
    )
    assert d3.target_exposures["AUSDT"] == 0.0
    assert "AUSDT" in d3.force_flattened_symbols
    assert d3.gross_leverage <= 0.80 + 1e-12
    assert d3.max_single_exposure <= 0.20 + 1e-12
    assert abs(d3.net_exposure) <= 0.05 + 1e-9

    # Bar 4: current single exposure drifted above cap (0.22 > 0.20, delta < band=0.03);
    # Risk Envelope cap MUST override No-Trade Band!
    d4 = engine.decide_bar(
        decision_bar_ms=4 * HOUR_MS,
        symbols=symbols,
        universe_mask={sym: True for sym in symbols},
        factor_values={"f1": {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -1.0, "DUSDT": -1.0}},
        current_exposures={"AUSDT": 0.22, "BUSDT": 0.18, "CUSDT": -0.20, "DUSDT": -0.20},
        drawdown=0.0,
    )
    assert d4.max_single_exposure <= 0.20 + 1e-12
    assert d4.gross_leverage <= 0.80 + 1e-12

    # Bar 5: No-Trade Band carry after flat prior bar with external residual exposure on zero scores
    # must preserve exact attribution sum and keep macro_offset_exposures == 0 when disabled.
    flat_engine = FactorPortfolioEngine(cfg)
    flat_engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask={sym: True for sym in symbols},
        factor_values={"f1": {sym: 0.0 for sym in symbols}},
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.0,
    )
    d5 = flat_engine.decide_bar(
        decision_bar_ms=2 * HOUR_MS,
        symbols=symbols,
        universe_mask={sym: True for sym in symbols},
        factor_values={"f1": {sym: 0.0 for sym in symbols}},
        current_exposures={"AUSDT": 0.01, "BUSDT": 0.0, "CUSDT": -0.01, "DUSDT": 0.0},
        drawdown=0.0,
    )
    assert d5.macro_offset_applied == 0.0
    for sym in symbols:
        assert d5.attribution.macro_offset_exposures[sym] == 0.0
        assert d5.attribution.factor_exposure_contributions["f1"][sym] == pytest.approx(
            d5.target_exposures[sym], abs=1e-12
        )


def test_drawdown_brake_halves_at_15pct_and_latches_kill_switch_at_25pct() -> None:
    symbols = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")
    cfg = FactorPortfolioConfig(
        name="dd_brake",
        factors=(FactorWeight(factor=_make_factor("f1"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=0.80,
            max_gross_leverage=2.0,
            max_single_exposure=0.20,
            max_net_exposure=0.0,
            no_trade_band=0.05,
            target_annual_volatility=None,
            drawdown_half_threshold=0.15,
            drawdown_kill_threshold=0.25,
        ),
    )
    engine = FactorPortfolioEngine(cfg)
    mask = {sym: True for sym in symbols}
    vals = {"f1": {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -1.0, "DUSDT": -1.0}}

    d_normal = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=vals,
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.10,
    )
    assert d_normal.drawdown_scale == 1.0
    assert d_normal.gross_leverage == pytest.approx(0.80, abs=1e-12)
    assert d_normal.kill_switch_triggered is False

    d_half = engine.decide_bar(
        decision_bar_ms=2 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=vals,
        current_exposures=d_normal.target_exposures,
        drawdown=0.16,
    )
    assert d_half.drawdown_scale == 0.5
    assert d_half.gross_leverage == pytest.approx(0.40, abs=1e-12)
    assert d_half.kill_switch_triggered is False

    # 25% drawdown triggers protection -> flattens everything even though exposures < no_trade_band
    d_kill = engine.decide_bar(
        decision_bar_ms=3 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=vals,
        current_exposures={"AUSDT": 0.02, "BUSDT": 0.02, "CUSDT": -0.02, "DUSDT": -0.02},
        drawdown=0.25,
    )
    assert d_kill.drawdown_scale == 0.0
    assert d_kill.kill_switch_triggered is True
    assert all(exp == 0.0 for exp in d_kill.target_exposures.values())

    # Latch remains active on subsequent bars until explicitly reset.
    d_after = engine.decide_bar(
        decision_bar_ms=4 * HOUR_MS,
        symbols=symbols,
        universe_mask=mask,
        factor_values=vals,
        current_exposures={sym: 0.0 for sym in symbols},
        drawdown=0.05,
    )
    assert d_after.kill_switch_triggered is True
    assert all(exp == 0.0 for exp in d_after.target_exposures.values())


def test_causal_helpers_and_portfolio_config_json_round_trip() -> None:
    # Causal volatility strictly uses observations provided (lagged history)
    returns = np.array([0.01, -0.01] * 20, dtype=np.float64)
    ann_vol = compute_lagged_annual_volatility(
        returns,
        lookback_bars=24,
        min_observations=12,
        annualization_hours=8760.0,
    )
    assert ann_vol is not None
    expected_std = float(np.std(returns[-24:], ddof=1))
    assert ann_vol == pytest.approx(expected_std * math.sqrt(8760.0), rel=1e-12)

    # Insufficient observations -> None
    assert (
        compute_lagged_annual_volatility(returns[:5], lookback_bars=24, min_observations=12) is None
    )

    # Causal macro offset from rising prices is positive and bounded in [-max_net, +max_net]
    prices = np.linspace(100.0, 130.0, 200, dtype=np.float64)
    offset = compute_causal_macro_offset(
        prices,
        MacroOffsetConfig(enabled=True, max_net_exposure=0.25, lookback_bars=168),
    )
    assert 0.0 < offset <= 0.25

    cfg = FactorPortfolioConfig(
        name="seed_combo",
        factors=(
            FactorWeight(factor=get_seed_factor("momentum_24h"), weight=0.5),
            FactorWeight(factor=get_seed_factor("funding_carry_24h"), weight=0.5),
        ),
        risk_envelope=RiskEnvelopeConfig(
            max_gross_leverage=1.8,
            max_single_exposure=0.18,
            no_trade_band=0.025,
            macro_offset=MacroOffsetConfig(enabled=True, max_net_exposure=0.20),
        ),
        rebalance_cadence_hours=4,
        description="Two-seed test portfolio",
    )
    restored = FactorPortfolioConfig.from_json(cfg.to_json())
    assert restored == cfg


@pytest.mark.parametrize("macro_enabled", [False, True])
def test_risk_envelope_and_attribution_invariants_hold_across_seeded_random_bars(
    macro_enabled: bool,
) -> None:
    rng = np.random.default_rng(42 if not macro_enabled else 99)
    symbols = tuple(f"COIN{i}USDT" for i in range(12))
    factors = (
        FactorWeight(factor=_make_factor("f1"), weight=0.5),
        FactorWeight(factor=_make_factor("f2"), weight=-0.3),
        FactorWeight(factor=_make_factor("f3"), weight=0.2),
    )
    risk = RiskEnvelopeConfig(
        base_gross_leverage=1.4,
        max_gross_leverage=2.0,
        max_single_exposure=0.20,
        max_net_exposure=0.05,
        no_trade_band=0.025,
        target_annual_volatility=0.35,
        macro_offset=MacroOffsetConfig(enabled=macro_enabled, max_net_exposure=0.25),
    )
    engine = FactorPortfolioEngine(
        FactorPortfolioConfig(name="stress_invariants", factors=factors, risk_envelope=risk)
    )

    current = {sym: 0.0 for sym in symbols}
    for bar_idx in range(40):
        mask = {sym: bool(rng.random() > 0.15) for sym in symbols}
        force_flatten = tuple(sym for sym in symbols if not mask[sym] and rng.random() > 0.5)
        fvals: dict[str, dict[str, float]] = {}
        for fw in factors:
            vec: dict[str, float] = {}
            for sym in symbols:
                vec[sym] = math.nan if rng.random() < 0.25 else float(rng.normal(0.0, 2.0))
            fvals[fw.factor.name] = vec

        dd = float(rng.uniform(0.0, 0.22))
        vol = float(rng.uniform(0.10, 0.90))
        macro_sig = float(rng.uniform(-0.50, 0.50))

        decision = engine.decide_bar(
            decision_bar_ms=(bar_idx + 1) * HOUR_MS,
            symbols=symbols,
            universe_mask=mask,
            factor_values=fvals,
            current_exposures=current,
            drawdown=dd,
            force_flatten_symbols=force_flatten,
            lagged_annual_volatility=vol,
            macro_offset_signal=macro_sig,
        )

        dd_scale = 0.5 if dd >= risk.drawdown_half_threshold else 1.0
        allowed_gross = risk.max_gross_leverage * dd_scale
        allowed_single = risk.max_single_exposure * dd_scale
        allowed_net = (
            risk.macro_offset.max_net_exposure if macro_enabled else risk.max_net_exposure
        ) * dd_scale

        assert decision.gross_leverage <= allowed_gross + 1e-9
        assert decision.max_single_exposure <= allowed_single + 1e-9
        assert abs(decision.net_exposure) <= allowed_net + 1e-9

        for sym in symbols:
            if not mask[sym] or sym in force_flatten:
                assert decision.target_exposures[sym] == 0.0
            comp = decision.attribution.composite_scores[sym]
            score_sum = sum(
                decision.attribution.factor_score_contributions[f][sym]
                for f in decision.attribution.factor_names
            )
            if math.isfinite(comp):
                assert score_sum == pytest.approx(comp, abs=1e-11)
            else:
                assert score_sum == 0.0

            exp_sum = (
                sum(
                    decision.attribution.factor_exposure_contributions[f][sym]
                    for f in decision.attribution.factor_names
                )
                + decision.attribution.macro_offset_exposures[sym]
            )
            assert exp_sum == pytest.approx(decision.target_exposures[sym], abs=1e-11)

        # Simulate small mark-to-market drift before next Decision Bar.
        current = {
            sym: decision.target_exposures[sym] * float(rng.uniform(0.95, 1.05)) for sym in symbols
        }
