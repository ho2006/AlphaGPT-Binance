"""TDD tests for deterministic evolutionary Factor discovery and orthogonal admission gate (#8)."""

from __future__ import annotations

import importlib.util
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphagpt_binance.data import ParquetMarketStore
from alphagpt_binance.factors import (
    MAX_AST_DEPTH,
    FactorPanel,
    FactorSpec,
    evaluate_factor_cpu,
    format_factor,
    get_seed_factors,
    parse_factor,
)
from alphagpt_binance.research.discovery import (
    FactorAdmissionConfig,
    FactorDiscoveryConfig,
    compute_pairwise_spearman,
    discover_factors_on_train_window,
    evaluate_single_factor_gate,
    verify_factor_prefix_invariance,
)

HOUR_MS = 3_600_000


def _hide_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "torch" else real_find_spec(name, package),
    )
    monkeypatch.setitem(sys.modules, "torch", None)


def _make_synthetic_training_panel_and_labels(
    *,
    t_len: int = 360,
    n_syms: int = 10,
    seed: int = 123,
    horizon_hours: int = 12,
) -> tuple[FactorPanel, np.ndarray]:
    """Build a synthetic multi-contract panel with distinct orthogonal predictive signals."""
    rng = np.random.default_rng(seed)
    start_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    bars_ms = start_ms + np.arange(1, t_len + 1, dtype=np.int64) * HOUR_MS
    symbols = tuple(f"SYM{i}USDT" for i in range(n_syms))

    # Construct independent latent drivers so multiple orthogonal Factors earn strong IC/ICIR.
    t_axis = np.arange(t_len, dtype=np.float64)[:, None]
    sym_idx = np.arange(n_syms, dtype=np.float64)[None, :]

    # Driver 1: persistent cross-sectional drift / momentum
    drift = np.linspace(-0.0012, 0.0012, n_syms)[None, :] + 0.0005 * np.sin(
        2.0 * math.pi * t_axis / 120.0 + 0.6 * sym_idx
    )
    noise_px = rng.normal(0.0, 0.004, size=(t_len, n_syms))
    log_ret = drift + noise_px
    close = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    open_px = np.vstack([close[:1], close[:-1]])
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.008, size=(t_len, n_syms)))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.008, size=(t_len, n_syms)))

    # Driver 2: orthogonal funding carry & premium signal
    funding = -0.0002 * np.cos(2.0 * math.pi * t_axis / 96.0 + 1.1 * sym_idx) + rng.normal(
        0.0, 0.00005, size=(t_len, n_syms)
    )
    premium = 0.0008 * np.sin(2.0 * math.pi * t_axis / 84.0 + 1.7 * sym_idx) + rng.normal(
        0.0, 0.0001, size=(t_len, n_syms)
    )
    mark_close = close * (1.0 + premium)

    # Driver 3: orthogonal volume / taker / OI dynamics
    quote_vol = np.exp(
        15.0
        + 0.4 * np.sin(2.0 * math.pi * t_axis / 60.0 + 0.9 * sym_idx)
        + rng.normal(0.0, 0.15, size=(t_len, n_syms))
    )
    vol = quote_vol / close
    taker_share = np.clip(
        0.5
        + 0.15 * np.sin(2.0 * math.pi * t_axis / 72.0 + 2.1 * sym_idx)
        + rng.normal(0.0, 0.03, size=(t_len, n_syms)),
        0.15,
        0.85,
    )
    oi_val = np.exp(
        16.5
        + 0.35 * np.cos(2.0 * math.pi * t_axis / 108.0 + 1.4 * sym_idx)
        + rng.normal(0.0, 0.10, size=(t_len, n_syms))
    )
    oi_qty = oi_val / close
    ls_ratio = np.exp(
        0.2 * np.sin(2.0 * math.pi * t_axis / 90.0 + 2.5 * sym_idx)
        + rng.normal(0.0, 0.05, size=(t_len, n_syms))
    )

    fields: dict[str, np.ndarray] = {
        "open": open_px,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "quote_volume": quote_vol,
        "trade_count": np.full((t_len, n_syms), 500.0, dtype=np.float64),
        "taker_buy_volume": vol * taker_share,
        "taker_buy_quote_volume": quote_vol * taker_share,
        "mark_open": open_px * (1.0 + premium),
        "mark_high": high * (1.0 + premium),
        "mark_low": low * (1.0 + premium),
        "mark_close": mark_close,
        "index_open": open_px,
        "index_high": high,
        "index_low": low,
        "index_close": close,
        "premium_open": premium,
        "premium_high": premium + 0.0001,
        "premium_low": premium - 0.0001,
        "premium_close": premium,
        "open_interest": oi_qty,
        "open_interest_value": oi_val,
        "top_trader_account_ls_ratio": ls_ratio,
        "top_trader_position_ls_ratio": ls_ratio * 1.03,
        "global_account_ls_ratio": ls_ratio * 0.97,
        "taker_buy_sell_vol_ratio": taker_share / (1.0 - taker_share),
        "funding_rate": funding,
    }
    mask = np.ones((t_len, n_syms), dtype=bool)
    panel = FactorPanel(
        decision_bars_ms=bars_ms,
        symbols=symbols,
        fields=fields,
        universe_mask=mask,
    )

    # Construct forward net demeaned labels aligned to multiple orthogonal signals.
    fwd = np.full((t_len, n_syms), np.nan, dtype=np.float64)
    for t in range(t_len - horizon_hours):
        raw_ret = (
            (close[t + horizon_hours] / close[t] - 1.0)
            - 12.0 * funding[t]
            + 0.015 * (taker_share[t] - 0.5)
            + 0.010 * np.log(oi_val[t] / np.maximum(oi_val[max(0, t - 24)], 1.0))
            + 0.008 * np.log(ls_ratio[t])
        )
        fwd[t] = raw_ret - float(np.mean(raw_ret))
    return panel, fwd


def test_discovery_is_deterministic_causal_orthogonal_and_bounded_by_pool_limits() -> None:
    panel, labels = _make_synthetic_training_panel_and_labels(t_len=320, n_syms=10, seed=77)
    seeds = get_seed_factors()
    cfg = FactorDiscoveryConfig(
        seed=2026,
        backend="cpu",
        population_size=24,
        generations=3,
        systematic_max_candidates=32,
        include_seed_pool=True,
        windows=(4, 12, 24, 48),
        admission=FactorAdmissionConfig(
            min_abs_rank_ic=0.01,
            min_abs_icir=0.05,
            min_subperiod_sign_consistency=0.50,
            max_factor_turnover=1.80,
            max_pairwise_spearman=0.70,
            min_admitted_factors=8,
            max_admitted_factors=20,
        ),
    )

    run_a = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=cfg,
        seed_factors=seeds,
        sample_stride=4,
    )
    run_b = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=cfg,
        seed_factors=seeds,
        sample_stride=4,
    )

    # Exact deterministic reproducibility across identical seed and training data.
    assert [c.expression for c in run_a.candidates] == [c.expression for c in run_b.candidates]
    assert [f.name for f in run_a.admitted_factors] == [f.name for f in run_b.admitted_factors]
    assert [format_factor(f.expr) for f in run_a.admitted_factors] == [
        format_factor(f.expr) for f in run_b.admitted_factors
    ]
    assert run_a.total_candidates_evaluated == run_b.total_candidates_evaluated
    assert run_a.total_candidates_evaluated >= len(seeds) + 20

    # Admitted Factor pool size is controlled in [8, 20].
    assert 8 <= len(run_a.admitted_factors) <= 20

    # Every admitted Factor obeys AST depth <= 3, prefix invariance, and |Spearman rho| < 0.7.
    admitted_arrays: list[np.ndarray] = []
    for spec in run_a.admitted_factors:
        assert spec.expr.depth <= MAX_AST_DEPTH
        assert verify_factor_prefix_invariance(spec.expr, panel) is True
        admitted_arrays.append(evaluate_factor_cpu(spec.expr, panel))

    for i in range(len(admitted_arrays)):
        for j in range(i + 1, len(admitted_arrays)):
            rho = compute_pairwise_spearman(
                admitted_arrays[i][::4],
                admitted_arrays[j][::4],
                panel.universe_mask[::4],
            )
            assert abs(rho) < 0.70, (
                f"Admitted Factors {run_a.admitted_factors[i].name} and "
                f"{run_a.admitted_factors[j].name} exceeded Spearman cap: |{rho:.4f}| >= 0.70"
            )

    # Full candidate trial history includes admitted and rejected expressions for DSR audit.
    admitted_exprs = {format_factor(f.expr) for f in run_a.admitted_factors}
    recorded_admitted = {c.expression for c in run_a.candidates if c.admitted}
    assert recorded_admitted == admitted_exprs
    assert any(not c.admitted and c.rejection_reason is not None for c in run_a.candidates)


def test_single_factor_admission_gate_enforces_ic_icir_consistency_turnover_and_orthogonality() -> (
    None
):
    rng = np.random.default_rng(404)
    t_len, n_syms = 240, 10
    start_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    bars_ms = start_ms + np.arange(1, t_len + 1, dtype=np.int64) * HOUR_MS
    symbols = tuple(f"C{i}USDT" for i in range(n_syms))
    mask = np.ones((t_len, n_syms), dtype=bool)

    # Target forward labels: smooth cross-sectional signal over time.
    t_grid = np.linspace(0.0, 4.0 * math.pi, t_len)[:, None]
    s_grid = np.linspace(-1.0, 1.0, n_syms)[None, :]
    strong_signal = np.sin(t_grid + 0.8 * s_grid) + 0.7 * s_grid
    labels = strong_signal - np.mean(strong_signal, axis=1, keepdims=True)
    labels = labels + rng.normal(0.0, 0.15, size=(t_len, n_syms))

    # 1. Strong durable low-turnover signal (passes all gates)
    f_strong = strong_signal.copy()
    # 2. Anti-correlated duplicate of strong signal (passes single gate, pruned by |rho| >= 0.7)
    f_duplicate = -strong_signal + rng.normal(0.0, 0.02, size=(t_len, n_syms))
    # 3. Pure noise signal (fails Rank IC / ICIR)
    f_noise = rng.normal(0.0, 1.0, size=(t_len, n_syms))
    # 4. Sign-flipping regime signal (+strong in first half, -strong in second half)
    f_flipping = strong_signal.copy()
    f_flipping[t_len // 2 :] = -f_flipping[t_len // 2 :]
    # 5. Ultra-high-turnover alternating sign signal that still aligns weakly on every bar
    alt = np.where((np.arange(t_len) % 2 == 0)[:, None], 1.0, -1.0)
    f_churn = 0.2 * strong_signal + 2.5 * alt * s_grid

    panel = FactorPanel(
        decision_bars_ms=bars_ms,
        symbols=symbols,
        fields={
            "close": np.exp(0.01 * np.cumsum(f_strong, axis=0)) * 100.0,
            "open": f_strong,
            "high": f_duplicate,
            "low": f_noise,
            "volume": f_flipping,
            "quote_volume": f_churn,
        },
        universe_mask=mask,
    )

    gate_cfg = FactorAdmissionConfig(
        min_abs_rank_ic=0.10,
        min_abs_icir=0.30,
        min_subperiod_sign_consistency=0.75,
        n_subperiods=4,
        max_factor_turnover=0.80,
        min_ic_observations=20,
        max_pairwise_spearman=0.70,
        min_admitted_factors=1,
        max_admitted_factors=10,
        relax_gate_if_below_min=False,
    )

    # Check individual single-factor gate evaluations directly via public API.
    res_strong = evaluate_single_factor_gate(
        name="strong",
        expr=parse_factor("cs_rank(open)"),
        values=evaluate_factor_cpu("cs_rank(open)", panel),
        demeaned_labels=labels,
        universe_mask=mask,
        admission=gate_cfg,
        source="seed",
        generation=0,
        complexity_penalty=0.02,
    )
    assert res_strong.rejection_reason is None
    assert abs(res_strong.mean_rank_ic) >= 0.10
    assert abs(res_strong.icir) >= 0.30
    assert res_strong.subperiod_sign_consistency >= 0.75
    assert res_strong.factor_turnover <= 0.80

    res_noise = evaluate_single_factor_gate(
        name="noise",
        expr=parse_factor("cs_rank(low)"),
        values=evaluate_factor_cpu("cs_rank(low)", panel),
        demeaned_labels=labels,
        universe_mask=mask,
        admission=gate_cfg,
        source="evolutionary",
        generation=1,
        complexity_penalty=0.02,
    )
    assert res_noise.rejection_reason in {"low_abs_rank_ic", "low_abs_icir"}

    res_flip = evaluate_single_factor_gate(
        name="flipping",
        expr=parse_factor("cs_rank(volume)"),
        values=evaluate_factor_cpu("cs_rank(volume)", panel),
        demeaned_labels=labels,
        universe_mask=mask,
        admission=gate_cfg,
        source="evolutionary",
        generation=1,
        complexity_penalty=0.02,
    )
    assert res_flip.rejection_reason in {
        "low_abs_rank_ic",
        "low_abs_icir",
        "low_subperiod_consistency",
    }

    res_churn = evaluate_single_factor_gate(
        name="churn",
        expr=parse_factor("cs_rank(quote_volume)"),
        values=evaluate_factor_cpu("cs_rank(quote_volume)", panel),
        demeaned_labels=labels,
        universe_mask=mask,
        admission=gate_cfg,
        source="evolutionary",
        generation=1,
        complexity_penalty=0.02,
    )
    assert res_churn.factor_turnover > 0.80
    assert res_churn.rejection_reason is not None

    # Joint orthogonal pruning: strong + anti-correlated duplicate -> only one admitted.
    seed_specs = (
        FactorSpec(
            name="strong_fac",
            expr=parse_factor("cs_rank(open)"),
            category="trend_momentum",
            description="Strong factor.",
        ),
        FactorSpec(
            name="dup_fac",
            expr=parse_factor("cs_rank(high)"),
            category="trend_momentum",
            description="Anti-correlated duplicate factor.",
        ),
    )
    disc_cfg = FactorDiscoveryConfig(
        seed=7,
        backend="cpu",
        population_size=4,
        generations=1,
        include_systematic_search=False,
        include_seed_pool=True,
        candidate_fields=("low",),  # noisy field only for GP so seeds isolate pruning
        admission=gate_cfg,
    )
    summary = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=disc_cfg,
        seed_factors=seed_specs,
        sample_stride=1,
    )
    admitted_names = {spec.name for spec in summary.admitted_factors}
    assert len(admitted_names & {"strong_fac", "dup_fac"}) == 1
    pruned = [c for c in summary.candidates if c.rejection_reason == "high_spearman_correlation"]
    assert any(c.name in {"strong_fac", "dup_fac"} for c in pruned)


def test_cuda_backend_fails_with_official_install_hint_when_torch_missing_and_auto_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel, labels = _make_synthetic_training_panel_and_labels(t_len=160, n_syms=6, seed=19)
    _hide_torch(monkeypatch)

    cuda_cfg = FactorDiscoveryConfig(
        seed=11,
        backend="cuda",
        population_size=8,
        generations=1,
        systematic_max_candidates=8,
        admission=FactorAdmissionConfig(min_admitted_factors=2, max_admitted_factors=6),
    )
    with pytest.raises(RuntimeError, match=r"https://download\.pytorch\.org/whl/cu128"):
        discover_factors_on_train_window(
            train_panel=panel,
            demeaned_labels=labels,
            config=cuda_cfg,
            seed_factors=get_seed_factors()[:4],
            sample_stride=4,
        )

    auto_cfg = FactorDiscoveryConfig(
        seed=11,
        backend="auto",
        population_size=8,
        generations=1,
        systematic_max_candidates=8,
        admission=FactorAdmissionConfig(min_admitted_factors=2, max_admitted_factors=6),
    )
    res = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=auto_cfg,
        seed_factors=get_seed_factors()[:4],
        sample_stride=4,
    )
    assert res.backend_used == "cpu"
    assert len(res.admitted_factors) >= 2


def test_cuda_discovery_matches_cpu_discovery_when_cuda_available() -> None:
    from alphagpt_binance.factors.cuda import cuda_backend_available

    if not cuda_backend_available():
        pytest.skip("NVIDIA CUDA PyTorch runtime is not available on this host")

    panel, labels = _make_synthetic_training_panel_and_labels(t_len=200, n_syms=8, seed=55)
    seeds = get_seed_factors()[:6]
    admission = FactorAdmissionConfig(min_admitted_factors=4, max_admitted_factors=10)
    cpu_res = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=FactorDiscoveryConfig(
            seed=99,
            backend="cpu",
            population_size=12,
            generations=2,
            systematic_max_candidates=16,
            admission=admission,
        ),
        seed_factors=seeds,
        sample_stride=4,
    )
    cuda_res = discover_factors_on_train_window(
        train_panel=panel,
        demeaned_labels=labels,
        config=FactorDiscoveryConfig(
            seed=99,
            backend="cuda",
            population_size=12,
            generations=2,
            systematic_max_candidates=16,
            admission=admission,
        ),
        seed_factors=seeds,
        sample_stride=4,
    )
    assert cuda_res.backend_used == "cuda"
    assert [f.name for f in cuda_res.admitted_factors] == [f.name for f in cpu_res.admitted_factors]
    assert [format_factor(f.expr) for f in cuda_res.admitted_factors] == [
        format_factor(f.expr) for f in cpu_res.admitted_factors
    ]


def _populate_discovery_store(
    root: Path,
    *,
    start_utc: datetime = datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
    days: int = 366,
    mutate_from_ms: int | None = None,
) -> ParquetMarketStore:
    """Create a compact, multi-symbol USD-M ParquetMarketStore for walk-forward discovery tests."""
    from alphagpt_binance.data import ContractSpec, MarginBracket, ParquetMarketStore

    store = ParquetMarketStore(root)
    start_ms = int(start_utc.timestamp() * 1000)
    hours = days * 24

    symbols_cfg = (
        ("BTCUSDT", 30_000.0, 0.00008, 8, 0.00010, 50_000_000.0),
        ("ETHUSDT", 2_000.0, 0.00006, 8, 0.00007, 35_000_000.0),
        ("SOLUSDT", 80.0, 0.00010, 8, -0.00014, 25_000_000.0),
        ("BNBUSDT", 350.0, 0.00002, 8, -0.00006, 20_000_000.0),
        ("XRPUSDT", 0.60, -0.00004, 4, 0.00015, 16_000_000.0),
        ("ADAUSDT", 0.45, -0.00006, 8, -0.00009, 14_000_000.0),
        ("DOGEUSDT", 0.12, 0.00003, 8, 0.00012, 12_000_000.0),
        ("AVAXUSDT", 28.0, -0.00002, 8, -0.00011, 11_000_000.0),
    )

    opens = start_ms + np.arange(hours, dtype=np.int64) * HOUR_MS
    closes = opens + HOUR_MS - 1
    decisions = opens + HOUR_MS
    step_idx = np.arange(hours, dtype=np.float64)
    macro_wave = 0.18 * np.sin(2.0 * math.pi * step_idx / (120.0 * 24.0))

    specs: list[ContractSpec] = []
    brackets: list[MarginBracket] = []

    with store.transaction() as tx:
        for idx, (sym, base_px, drift, fund_interval, base_funding, qvol) in enumerate(symbols_cfg):
            phase = 0.85 * idx
            idio_cycle = 0.09 * np.sin(2.0 * math.pi * step_idx / (30.0 * 24.0) + phase)
            short_osc = 0.015 * np.cos(2.0 * math.pi * step_idx / 48.0 + phase)
            px = base_px * np.exp(drift * step_idx + macro_wave + idio_cycle + short_osc)
            mark_px = px * (1.0 + 0.0003 * np.sin(step_idx * 0.09 + idx))
            qvol_arr = qvol * (1.0 + 0.30 * np.sin(step_idx * 0.06 + idx))
            vol_arr = qvol_arr / px
            oi_val = qvol_arr * (3.5 + 0.4 * np.cos(step_idx * 0.04 + idx))
            oi_qty = oi_val / px
            taker_ratio = 0.5 + 0.12 * np.sin(step_idx * 0.07 + idx)
            ls_ratio = 1.0 + 0.15 * np.sin(step_idx * 0.05 + idx)

            f_mask = ((decisions // HOUR_MS) % fund_interval) == 0
            f_times = decisions[f_mask]
            f_rates = base_funding + 0.00006 * np.sin(np.arange(f_times.size) * 0.12 + idx)

            if mutate_from_ms is not None:
                mut_rows = decisions >= mutate_from_ms
                flip = -1.0 if idx % 2 == 0 else 1.0
                px = np.where(mut_rows, px * (1.8 + 0.4 * flip), px)
                mark_px = np.where(mut_rows, px * 1.01, mark_px)
                qvol_arr = np.where(mut_rows, qvol_arr * 5.0 + 1e6 * (idx + 1), qvol_arr)
                vol_arr = qvol_arr / px
                oi_val = np.where(mut_rows, oi_val * 3.0, oi_val)
                oi_qty = oi_val / px
                taker_ratio = np.where(mut_rows, 0.85 - 0.5 * (idx % 2), taker_ratio)
                ls_ratio = np.where(mut_rows, 2.5 - 0.2 * idx, ls_ratio)
                f_rates = np.where(f_times >= mutate_from_ms, -5.0 * f_rates, f_rates)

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
                    "top_trader_account_ls_ratio": ls_ratio,
                    "top_trader_position_ls_ratio": ls_ratio * 1.02,
                    "global_account_ls_ratio": ls_ratio * 0.98,
                    "taker_buy_sell_vol_ratio": taker_ratio / (1.0 - taker_ratio),
                    "metrics_sample_count": np.full(hours, 12, dtype=np.int32),
                }
            )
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
            tx.prepare_symbol_partitions(symbol=sym, bars_frame=bars_df, funding_frame=funding_df)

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


def test_purged_walk_forward_discovery_is_strictly_isolated_from_test_window_data(
    tmp_path: Path,
) -> None:
    from alphagpt_binance.portfolio import FactorPortfolioConfig
    from alphagpt_binance.research import (
        CombinerConfig,
        ResearchConfig,
        SealedHoldoutPolicy,
        WalkForwardConfig,
        run_purged_walk_forward,
    )

    store_orig = _populate_discovery_store(tmp_path / "store_orig", days=366)

    disc_cfg = FactorDiscoveryConfig(
        seed=1337,
        backend="cpu",
        population_size=16,
        generations=2,
        systematic_max_candidates=20,
        windows=(4, 12, 24, 48),
        admission=FactorAdmissionConfig(
            min_abs_rank_ic=0.01,
            min_abs_icir=0.05,
            min_subperiod_sign_consistency=0.50,
            max_factor_turnover=1.80,
            max_pairwise_spearman=0.70,
            min_admitted_factors=8,
            max_admitted_factors=20,
        ),
    )
    research_cfg = ResearchConfig(
        walk_forward=WalkForwardConfig(
            train_window_months=4,
            test_window_months=2,
            window_mode="expanding",
            purge_hours=24,
            embargo_hours=48,
        ),
        combiner=CombinerConfig(method="ridge", label_horizon_hours=24),
        holdout=SealedHoldoutPolicy(holdout_months=2, allow_final_unlock=False),
        rebalance_cadence_hours=4,
        use_dynamic_universe=False,
        discovery=disc_cfg,
    )

    out_orig = run_purged_walk_forward(store_orig, research_cfg)
    assert len(out_orig.folds) >= 2

    fold0_orig = out_orig.folds[0]
    assert fold0_orig.discovery is not None
    assert 8 <= len(fold0_orig.admitted_factors) <= 20
    assert fold0_orig.discovery.max_admitted_pairwise_spearman < 0.70
    for spec in fold0_orig.admitted_factors:
        assert spec.expr.depth <= MAX_AST_DEPTH

    # Mutate Decision Bars >= fold0.test_start_ms; Fold 0 discovery & fit must be bit-identical.
    store_mut = _populate_discovery_store(
        tmp_path / "store_mut",
        days=366,
        mutate_from_ms=fold0_orig.spec.test_start_ms,
    )
    out_mut = run_purged_walk_forward(store_mut, research_cfg)
    fold0_mut = out_mut.folds[0]
    assert fold0_mut.discovery is not None

    assert fold0_orig.discovery.candidates == fold0_mut.discovery.candidates
    assert [f.name for f in fold0_orig.admitted_factors] == [
        f.name for f in fold0_mut.admitted_factors
    ]
    assert [format_factor(f.expr) for f in fold0_orig.admitted_factors] == [
        format_factor(f.expr) for f in fold0_mut.admitted_factors
    ]
    assert fold0_orig.fit.factor_weights == fold0_mut.fit.factor_weights

    # Locked portfolio round-trips cleanly through JSON and matches final fold admitted Factors.
    reloaded = FactorPortfolioConfig.from_json(out_orig.locked_portfolio.to_json())
    assert reloaded == out_orig.locked_portfolio
    final_admitted_names = {spec.name for spec in out_orig.folds[-1].admitted_factors}
    assert set(reloaded.factor_names).issubset(final_admitted_names)


def test_research_cli_with_symbolic_discovery_exports_formulas_dsr_attribution_and_baselines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import json

    from alphagpt_binance.cli.main import RuntimeContext, run_cli
    from alphagpt_binance.runtime import HttpResponse, InMemoryHttpTransport, ManualClock

    store_dir = tmp_path / "store"
    _populate_discovery_store(store_dir, days=300)

    def _ctx() -> RuntimeContext:
        return RuntimeContext(
            clock=ManualClock(datetime(2026, 4, 1, 8, 0, tzinfo=UTC)),
            http=InMemoryHttpTransport(
                lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
            ),
        )

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    base_argv = [
        "research",
        "--store",
        str(store_dir),
        "--combiner",
        "ridge",
        "--train-months",
        "3",
        "--test-months",
        "2",
        "--holdout-months",
        "2",
        "--cadence-hours",
        "4",
        "--no-dynamic-universe",
        "--discover",
        "--discovery-seed",
        "777",
        "--discovery-backend",
        "cpu",
        "--discovery-population",
        "12",
        "--discovery-generations",
        "2",
        "--discovery-min-factors",
        "8",
        "--discovery-max-factors",
        "16",
        "--discovery-max-corr",
        "0.70",
        "--discovery-min-ic",
        "0.01",
        "--discovery-min-icir",
        "0.05",
        "--discovery-min-consistency",
        "0.50",
        "--discovery-max-turnover",
        "1.80",
        "--json",
    ]

    stdout_a, stderr_a = io.StringIO(), io.StringIO()
    code_a = run_cli(
        [*base_argv, "--output-dir", str(out_a)], context=_ctx(), stdout=stdout_a, stderr=stderr_a
    )
    assert code_a == 0, stderr_a.getvalue()
    assert stderr_a.getvalue() == ""

    stdout_b, stderr_b = io.StringIO(), io.StringIO()
    code_b = run_cli(
        [*base_argv, "--output-dir", str(out_b)], context=_ctx(), stdout=stdout_b, stderr=stderr_b
    )
    assert code_b == 0, stderr_b.getvalue()

    payload_a = json.loads(stdout_a.getvalue())
    payload_b = json.loads(stdout_b.getvalue())

    # Deterministic end-to-end reproducibility
    assert payload_a["discovery"] == payload_b["discovery"]
    assert payload_a["candidate"]["metrics"] == payload_b["candidate"]["metrics"]
    assert payload_a["dsr"] == payload_b["dsr"]
    assert payload_a["baselines"] == payload_b["baselines"]

    disc = payload_a["discovery"]
    assert disc is not None
    assert disc["backend_used"] == "cpu"
    assert disc["seed"] == 777
    assert disc["max_depth"] <= MAX_AST_DEPTH
    assert disc["max_pairwise_spearman"] == pytest.approx(0.70)
    assert disc["total_trials_evaluated"] >= 20
    assert disc["unique_candidate_expressions"] >= 20
    assert disc["effective_trials_for_dsr"] >= disc["unique_candidate_expressions"]
    assert payload_a["dsr"]["n_trials"] == disc["effective_trials_for_dsr"]

    promoted = disc["promoted_factors"]
    assert len(promoted) >= 8
    for item in promoted:
        assert item["depth"] <= MAX_AST_DEPTH
        assert item["expression"]
        assert item["source"] in {"seed", "systematic", "evolutionary"}

    # Baseline Suite comparison & Factor marginal attribution present in same report package
    assert set(payload_a["baselines"].keys()) == {
        "btc_buy_and_hold",
        "equal_weight_funding_carry",
        "cross_sectional_momentum",
        "equal_weight_seed_factors",
    }
    assert set(payload_a["alpha_vs_baselines"].keys()) == set(payload_a["baselines"].keys())
    assert len(payload_a["factor_attribution"]) >= 8
    attr_by_name = {row["factor_name"]: row for row in payload_a["factor_attribution"]}
    for item in promoted:
        assert "backfill_folds" in item
        if item["name"] in attr_by_name:
            # Verify attribution Mean Train IC is not zero-diluted across unpromoted folds.
            assert attr_by_name[item["name"]]["mean_train_ic"] == pytest.approx(
                item["mean_train_ic"], abs=1e-6
            )

    # Complete exported artifact package including discovered_factors.json
    for fname in (
        "report.md",
        "metrics.json",
        "discovered_factors.json",
        "equity_curve.parquet",
        "baseline_equity_curves.parquet",
        "factor_attribution.parquet",
        "walk_forward_folds.parquet",
        "locked_portfolio.json",
    ):
        assert (out_a / fname).is_file(), f"Missing exported artifact {fname}"

    report_md = (out_a / "report.md").read_text(encoding="utf-8")
    assert report_md == (out_b / "report.md").read_text(encoding="utf-8")
    assert "Symbolic Factor Discovery & Orthogonal Admission Gate" in report_md
    assert "Baseline Suite" in report_md
    assert "Deflated Sharpe Ratio" in report_md
    for item in promoted[:5]:
        assert item["expression"] in report_md

    discovered_doc = json.loads((out_a / "discovered_factors.json").read_text(encoding="utf-8"))
    assert discovered_doc == json.loads(
        (out_b / "discovered_factors.json").read_text(encoding="utf-8")
    )
    assert discovered_doc["effective_trials_for_dsr"] == disc["effective_trials_for_dsr"]
    assert len(discovered_doc["folds"]) == len(payload_a["folds"])
    for fold_doc in discovered_doc["folds"]:
        assert 8 <= fold_doc["admitted_count"] <= 16
        assert fold_doc["max_admitted_pairwise_spearman"] < 0.70

    # Exported locked_portfolio.json replays cleanly through BacktestBroker via backtest CLI.
    bt_out, bt_err = io.StringIO(), io.StringIO()
    bt_code = run_cli(
        [
            "backtest",
            "--store",
            str(store_dir),
            "--portfolio-config",
            str(out_a / "locked_portfolio.json"),
            "--no-dynamic-universe",
            "--json",
        ],
        context=_ctx(),
        stdout=bt_out,
        stderr=bt_err,
    )
    assert bt_code == 0, bt_err.getvalue()
    bt_payload = json.loads(bt_out.getvalue())
    assert bt_payload["metrics"]["decision_bar_count"] > 0

    # --strict-discovery-gate disables backfill and rejects cleanly when no Factor clears high bar.
    strict_err = io.StringIO()
    strict_code = run_cli(
        [
            "research",
            "--store",
            str(store_dir),
            "--train-months",
            "3",
            "--test-months",
            "2",
            "--holdout-months",
            "2",
            "--no-dynamic-universe",
            "--discover",
            "--discovery-backend",
            "cpu",
            "--discovery-population",
            "6",
            "--discovery-generations",
            "1",
            "--discovery-min-ic",
            "0.99",
            "--strict-discovery-gate",
        ],
        context=_ctx(),
        stdout=io.StringIO(),
        stderr=strict_err,
    )
    assert strict_code == 1
    assert "admitted zero Factors" in strict_err.getvalue()

    # CLI reports official PyTorch CUDA install hint if --discovery-backend cuda lacks torch.
    _hide_torch(monkeypatch)
    cuda_err = io.StringIO()
    cuda_code = run_cli(
        [
            "research",
            "--store",
            str(store_dir),
            "--train-months",
            "3",
            "--test-months",
            "2",
            "--holdout-months",
            "2",
            "--no-dynamic-universe",
            "--discover",
            "--discovery-backend",
            "cuda",
        ],
        context=_ctx(),
        stdout=io.StringIO(),
        stderr=cuda_err,
    )
    assert cuda_code == 1
    assert "https://download.pytorch.org/whl/cu128" in cuda_err.getvalue()
