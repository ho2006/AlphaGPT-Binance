"""Deflated Sharpe Ratio (DSR), yearly/regime breakdowns, and Factor marginal attribution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from alphagpt_binance.data.models import DAY_MS, HOUR_MS
from alphagpt_binance.execution.broker import FundingSettlementInput
from alphagpt_binance.factors.ast import EPS
from alphagpt_binance.factors.panel import FactorPanel
from alphagpt_binance.research.combiners import FoldFactorFit, rasterize_bar_funding

EULER_GAMMA: float = 0.5772156649015329
RegimeLabel = Literal["bull", "bear"]


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function using math.erfc."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam rational approximation + Newton refinement)."""
    if not (0.0 < p < 1.0):
        if p <= 0.0:
            return -math.inf
        return math.inf

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # One Newton-Raphson polish step for full double precision.
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    if pdf > 0.0:
        x -= (norm_cdf(x) - p) / pdf
    return x


@dataclass(frozen=True, slots=True)
class DsrDiagnostics:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) multiple-testing diagnostic."""

    observed_sharpe_annualized: float
    observed_sharpe_per_bar: float
    expected_max_sharpe_null: float
    expected_max_sharpe_null_annualized: float
    skewness: float
    kurtosis: float
    n_observations: int
    n_trials: int
    dsr_probability: float
    pass_threshold: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class YearlyBreakdownRow:
    """Per-UTC-calendar-year performance digest for candidate vs BTC Buy & Hold."""

    year: int
    decision_bar_count: int
    total_return: float
    daily_sharpe: float
    max_drawdown: float
    annualized_volatility: float
    total_turnover: float
    btc_return: float | None
    excess_return_vs_btc: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RegimeBreakdownRow:
    """Causal Bull vs Bear market regime performance digest."""

    regime: RegimeLabel
    decision_bar_count: int
    share_of_bars: float
    compounded_return: float
    annualized_return: float
    daily_sharpe: float
    max_drawdown: float
    mean_bar_turnover: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FactorMarginalAttributionRow:
    """Per-Factor marginal return attribution, exposure share, and weight stability."""

    factor_name: str
    mean_weight: float
    weight_std: float
    mean_train_ic: float
    mean_train_icir: float
    mean_abs_exposure: float
    exposure_share: float
    gross_marginal_return: float
    net_marginal_return_est: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_daily_returns(
    equity_curve: pd.DataFrame,
    *,
    initial_equity: float | None = None,
) -> npt.NDArray[np.float64]:
    """Extract UTC end-of-day returns using the exact `(decision_bar_ms - 1) // DAY_MS` bucket."""
    if equity_curve.empty:
        return np.empty(0, dtype=np.float64)
    bars_ms = equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
    equities = equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
    day_buckets = (bars_ms - 1) // DAY_MS

    daily_close_equities: list[float] = []
    for idx in range(equities.size):
        if idx == equities.size - 1 or day_buckets[idx] != day_buckets[idx + 1]:
            daily_close_equities.append(float(equities[idx]))

    start_eq = float(initial_equity) if initial_equity is not None else float(equities[0])
    daily_rets: list[float] = []
    prev_eq = start_eq
    for eq in daily_close_equities:
        if prev_eq > 0.0 and math.isfinite(eq):
            daily_rets.append((eq / prev_eq) - 1.0)
        prev_eq = eq
    return np.asarray(daily_rets, dtype=np.float64)


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | npt.NDArray[np.float64],
    *,
    n_trials: int,
    annualization_days: float = 365.0,
    pass_threshold: float = 0.95,
    trial_sharpe_variance: float | None = None,
) -> DsrDiagnostics:
    """Compute Deflated Sharpe Ratio accounting for skewness, kurtosis, and trial count."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    arr = np.asarray(returns, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    t_obs = int(finite.size)

    if t_obs < 3:
        return DsrDiagnostics(
            observed_sharpe_annualized=0.0,
            observed_sharpe_per_bar=0.0,
            expected_max_sharpe_null=0.0,
            expected_max_sharpe_null_annualized=0.0,
            skewness=0.0,
            kurtosis=3.0,
            n_observations=t_obs,
            n_trials=n_trials,
            dsr_probability=0.0,
            pass_threshold=pass_threshold,
            passed=False,
        )

    mean_r = float(np.mean(finite))
    std_r = float(np.std(finite, ddof=1))
    if not math.isfinite(std_r) or std_r <= EPS:
        return DsrDiagnostics(
            observed_sharpe_annualized=0.0,
            observed_sharpe_per_bar=0.0,
            expected_max_sharpe_null=0.0,
            expected_max_sharpe_null_annualized=0.0,
            skewness=0.0,
            kurtosis=3.0,
            n_observations=t_obs,
            n_trials=n_trials,
            dsr_probability=0.0,
            pass_threshold=pass_threshold,
            passed=False,
        )

    sr_bar = mean_r / std_r
    ann_scale = math.sqrt(annualization_days)
    sr_ann = sr_bar * ann_scale

    centered = finite - mean_r
    m2 = float(np.mean(centered**2))
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    skew = m3 / (m2**1.5) if m2 > EPS else 0.0
    kurt = m4 / (m2**2) if m2 > EPS else 3.0

    if n_trials == 1:
        sr_0 = 0.0
    else:
        var_sr = (
            float(trial_sharpe_variance)
            if (
                trial_sharpe_variance is not None
                and math.isfinite(trial_sharpe_variance)
                and trial_sharpe_variance > 0.0
            )
            else 1.0 / float(t_obs - 1)
        )
        p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / float(n_trials))))
        p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / (float(n_trials) * math.e))))
        sr_0 = math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * norm_ppf(p1) + EULER_GAMMA * norm_ppf(p2))

    denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar * sr_bar)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = (sr_bar - sr_0) * math.sqrt(float(t_obs - 1)) / denom
    dsr_prob = float(min(1.0, max(0.0, norm_cdf(z_stat))))

    return DsrDiagnostics(
        observed_sharpe_annualized=sr_ann,
        observed_sharpe_per_bar=sr_bar,
        expected_max_sharpe_null=sr_0,
        expected_max_sharpe_null_annualized=sr_0 * ann_scale,
        skewness=skew,
        kurtosis=kurt,
        n_observations=t_obs,
        n_trials=n_trials,
        dsr_probability=dsr_prob,
        pass_threshold=pass_threshold,
        passed=dsr_prob >= pass_threshold,
    )


def _segment_metrics(
    *,
    bars_ms: npt.NDArray[np.int64],
    equities: npt.NDArray[np.float64],
    prev_equity_before_segment: float,
) -> tuple[float, float, float, float]:
    """Compute (total_return, daily_sharpe, max_drawdown, annualized_vol) for a bar slice."""
    if equities.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    start_eq = (
        prev_equity_before_segment if prev_equity_before_segment > 0.0 else float(equities[0])
    )
    end_eq = float(equities[-1])
    total_ret = (end_eq / start_eq) - 1.0 if start_eq > 0.0 else 0.0

    # Local max drawdown inside segment
    peak = start_eq
    max_dd = 0.0
    for eq in equities:
        eq_f = float(eq)
        if eq_f > peak:
            peak = eq_f
        if peak > 0.0:
            dd = max(0.0, 1.0 - eq_f / peak)
            if dd > max_dd:
                max_dd = dd

    # Hourly returns for annualized vol
    h_rets: list[float] = []
    prev_e = start_eq
    for eq in equities:
        eq_f = float(eq)
        if prev_e > 0.0 and math.isfinite(eq_f):
            h_rets.append((eq_f / prev_e) - 1.0)
        prev_e = eq_f
    ann_vol = (
        float(np.std(np.asarray(h_rets, dtype=np.float64), ddof=1)) * math.sqrt(8760.0)
        if len(h_rets) >= 2
        else 0.0
    )

    # Daily Sharpe
    seg_df = pd.DataFrame({"decision_bar_ms": bars_ms, "equity": equities})
    daily_rets = extract_daily_returns(seg_df, initial_equity=start_eq)
    if daily_rets.size >= 2:
        d_std = float(np.std(daily_rets, ddof=1))
        daily_sharpe = (
            float(np.mean(daily_rets) / d_std * math.sqrt(365.0)) if d_std > 1e-12 else 0.0
        )
    else:
        daily_sharpe = 0.0

    return total_ret, daily_sharpe, max_dd, ann_vol


def compute_yearly_breakdown(
    equity_curve: pd.DataFrame,
    btc_equity_curve: pd.DataFrame | None = None,
    *,
    initial_equity: float | None = None,
) -> tuple[YearlyBreakdownRow, ...]:
    """Break down OOS performance by UTC calendar year alongside BTC Buy & Hold."""
    if equity_curve.empty:
        return ()

    bars_ms = equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
    equities = equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
    turnovers = equity_curve["bar_turnover"].to_numpy(dtype=np.float64, copy=False)
    years = np.array(
        [datetime.fromtimestamp((int(ms) - 1) / 1000, tz=UTC).year for ms in bars_ms],
        dtype=np.int32,
    )

    btc_eq_by_bar: dict[int, float] = {}
    if btc_equity_curve is not None and not btc_equity_curve.empty:
        b_ms = btc_equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
        b_eq = btc_equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
        btc_eq_by_bar = {int(b_ms[i]): float(b_eq[i]) for i in range(b_ms.size)}

    rows: list[YearlyBreakdownRow] = []
    unique_years = sorted(set(int(y) for y in years))
    for yr in unique_years:
        idx = np.flatnonzero(years == yr)
        first_i = int(idx[0])
        if first_i > 0:
            prev_eq = float(equities[first_i - 1])
        else:
            prev_eq = float(initial_equity) if initial_equity is not None else float(equities[0])
        tot_ret, d_sharpe, max_dd, ann_vol = _segment_metrics(
            bars_ms=bars_ms[idx],
            equities=equities[idx],
            prev_equity_before_segment=prev_eq,
        )

        btc_ret: float | None = None
        excess_ret: float | None = None
        if btc_eq_by_bar:
            end_bar = int(bars_ms[int(idx[-1])])
            if first_i > 0:
                b0 = btc_eq_by_bar.get(int(bars_ms[first_i - 1]))
            else:
                b0 = (
                    float(initial_equity)
                    if initial_equity is not None
                    else btc_eq_by_bar.get(int(bars_ms[first_i]))
                )
            b1 = btc_eq_by_bar.get(end_bar)
            if b0 is not None and b1 is not None and b0 > 0.0:
                btc_ret = (b1 / b0) - 1.0
                excess_ret = tot_ret - btc_ret

        rows.append(
            YearlyBreakdownRow(
                year=yr,
                decision_bar_count=int(idx.size),
                total_return=tot_ret,
                daily_sharpe=d_sharpe,
                max_drawdown=max_dd,
                annualized_volatility=ann_vol,
                total_turnover=float(np.sum(turnovers[idx])),
                btc_return=btc_ret,
                excess_return_vs_btc=excess_ret,
            )
        )
    return tuple(rows)


def compute_bull_bear_regime_breakdown(
    equity_curve: pd.DataFrame,
    *,
    reference_prices: npt.NDArray[np.float64],
    reference_bars_ms: npt.NDArray[np.int64],
    lookback_bars: int = 720,
    initial_equity: float | None = None,
) -> tuple[RegimeBreakdownRow, ...]:
    """Segment OOS bars causally into Bull (`rolling_ret >= 0`) and Bear (`rolling_ret < 0`)."""
    if equity_curve.empty or reference_prices.size == 0:
        return ()

    bars_ms = equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
    equities = equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
    turnovers = equity_curve["bar_turnover"].to_numpy(dtype=np.float64, copy=False)
    n_oos = int(bars_ms.size)

    # Compute strictly causal rolling reference trend on `reference_bars_ms`.
    ref_pos = np.searchsorted(reference_bars_ms, bars_ms, side="left")
    ref_pos = np.clip(ref_pos, 0, reference_prices.size - 1)
    is_bull = np.ones(n_oos, dtype=bool)
    for i in range(n_oos):
        r_idx = int(ref_pos[i])
        past_idx = max(0, r_idx - lookback_bars)
        p_now = float(reference_prices[r_idx])
        p_past = float(reference_prices[past_idx])
        if math.isfinite(p_now) and math.isfinite(p_past) and p_past > 0.0 and p_now > 0.0:
            is_bull[i] = (p_now / p_past - 1.0) >= 0.0

    # Per-bar compounded returns (including bar-0 entry cost/return when initial_equity is known).
    bar_rets = np.zeros(n_oos, dtype=np.float64)
    if initial_equity is not None and initial_equity > 0.0 and math.isfinite(equities[0]):
        bar_rets[0] = (float(equities[0]) / float(initial_equity)) - 1.0
    for i in range(1, n_oos):
        if equities[i - 1] > 0.0 and math.isfinite(equities[i]):
            bar_rets[i] = (equities[i] / equities[i - 1]) - 1.0

    results: list[RegimeBreakdownRow] = []
    for label, flag in (("bull", True), ("bear", False)):
        idx = np.flatnonzero(is_bull == flag)
        if idx.size == 0:
            continue
        reg_rets = bar_rets[idx]
        # Synthetic equity curve compounding strictly across bars in this regime
        reg_eq = np.cumprod(1.0 + reg_rets)
        comp_ret = float(reg_eq[-1] - 1.0)
        elapsed_years = max(float(idx.size) * HOUR_MS / (365.0 * DAY_MS), 1.0 / 8760.0)
        if reg_eq[-1] <= 0.0:
            ann_ret = -1.0
        else:
            try:
                ann_ret = math.pow(float(reg_eq[-1]), 1.0 / elapsed_years) - 1.0
            except OverflowError:
                ann_ret = 1e9
            if not math.isfinite(ann_ret):
                ann_ret = 1e9

        peaks = np.maximum.accumulate(np.concatenate(([1.0], reg_eq)))[1:]
        max_dd = float(np.max(np.where(peaks > 0.0, np.maximum(0.0, 1.0 - reg_eq / peaks), 0.0)))

        # Aggregate bar returns inside regime by UTC day for regime daily Sharpe
        day_keys = (bars_ms[idx] - 1) // DAY_MS
        day_rets: list[float] = []
        day_acc = 1.0
        for pos in range(idx.size):
            day_acc *= 1.0 + float(reg_rets[pos])
            if pos == idx.size - 1 or day_keys[pos] != day_keys[pos + 1]:
                day_rets.append(day_acc - 1.0)
                day_acc = 1.0
        if len(day_rets) >= 2:
            d_arr = np.asarray(day_rets, dtype=np.float64)
            d_std = float(np.std(d_arr, ddof=1))
            d_sharpe = float(np.mean(d_arr) / d_std * math.sqrt(365.0)) if d_std > 1e-12 else 0.0
        else:
            d_sharpe = 0.0

        regime_lit: RegimeLabel = "bull" if label == "bull" else "bear"
        results.append(
            RegimeBreakdownRow(
                regime=regime_lit,
                decision_bar_count=int(idx.size),
                share_of_bars=float(idx.size) / float(n_oos),
                compounded_return=comp_ret,
                annualized_return=ann_ret,
                daily_sharpe=d_sharpe,
                max_drawdown=max_dd,
                mean_bar_turnover=float(np.mean(turnovers[idx])),
            )
        )
    return tuple(results)


def compute_factor_marginal_attribution(
    *,
    attribution_frame: pd.DataFrame,
    panel: FactorPanel,
    funding_schedule: Mapping[int, Sequence[FundingSettlementInput]],
    fold_fits: Sequence[FoldFactorFit],
    equity_curve: pd.DataFrame,
    initial_equity: float,
) -> tuple[FactorMarginalAttributionRow, ...]:
    """Compute per-Factor marginal return contribution, exposure share, and weight stability."""
    t_len, n_syms = panel.shape
    bars_ms = panel.decision_bars_ms
    close = panel.get_field("close")
    sym_to_col = {sym: idx for idx, sym in enumerate(panel.symbols)}
    bar_to_idx = {int(bars_ms[i]): i for i in range(t_len)}

    # Next-bar net return matrix r_next[t, i] for holding from bar t to t+1.
    bar_funding = rasterize_bar_funding(
        t_len=t_len,
        symbols=panel.symbols,
        funding_schedule=funding_schedule,
    )

    next_net_ret = np.zeros((t_len, n_syms), dtype=np.float64)
    for t in range(t_len - 1):
        valid = (
            np.isfinite(close[t])
            & np.isfinite(close[t + 1])
            & (close[t] > 0.0)
            & (close[t + 1] > 0.0)
        )
        if bool(np.any(valid)):
            next_net_ret[t, valid] = (close[t + 1, valid] / close[t, valid] - 1.0) - bar_funding[
                t + 1, valid
            ]

    # Per-bar execution cost return fraction: (bar_fees + bar_slippage) / equity_before_bar.
    bar_cost_frac_by_ms: dict[int, float] = {}
    if not equity_curve.empty:
        eq_bars = equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
        eq_vals = equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
        fees_arr = equity_curve["bar_fees"].to_numpy(dtype=np.float64, copy=False)
        slip_arr = equity_curve["bar_slippage_cost"].to_numpy(dtype=np.float64, copy=False)
        prev_eq = initial_equity
        for i in range(eq_bars.size):
            cost_usdt = float(fees_arr[i]) + float(slip_arr[i])
            bar_cost_frac_by_ms[int(eq_bars[i])] = cost_usdt / prev_eq if prev_eq > 0.0 else 0.0
            prev_eq = float(eq_vals[i])

    all_factors: list[str] = []
    seen: set[str] = set()
    for fit in fold_fits:
        for fname in fit.factor_weights:
            if fname not in seen:
                seen.add(fname)
                all_factors.append(fname)
    if not attribution_frame.empty:
        for fname_obj in attribution_frame["factor_name"].unique():
            fname = str(fname_obj)
            if fname not in seen:
                seen.add(fname)
                all_factors.append(fname)

    gross_contrib: dict[str, float] = {fname: 0.0 for fname in all_factors}
    cost_contrib: dict[str, float] = {fname: 0.0 for fname in all_factors}
    abs_exp_sum: dict[str, float] = {fname: 0.0 for fname in all_factors}
    n_oos_bars = (
        int(attribution_frame["decision_bar_ms"].nunique()) if not attribution_frame.empty else 1
    )

    if not attribution_frame.empty:
        f_bars = attribution_frame["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
        f_syms = attribution_frame["symbol"].to_numpy(copy=False)
        f_names = attribution_frame["factor_name"].to_numpy(copy=False)
        f_exps = attribution_frame["exposure_contribution"].to_numpy(dtype=np.float64, copy=False)

        bar_total_abs_exp: dict[int, float] = {}
        bar_factor_abs_exp: dict[tuple[int, str], float] = {}
        for i in range(f_bars.size):
            b_ms = int(f_bars[i])
            b_idx_opt = bar_to_idx.get(b_ms)
            col_opt = sym_to_col.get(str(f_syms[i]))
            if b_idx_opt is None or col_opt is None:
                continue
            exp_val = float(f_exps[i])
            if not math.isfinite(exp_val):
                continue
            fname = str(f_names[i])
            gross_contrib[fname] = gross_contrib.get(fname, 0.0) + exp_val * float(
                next_net_ret[b_idx_opt, col_opt]
            )
            abs_e = abs(exp_val)
            abs_exp_sum[fname] = abs_exp_sum.get(fname, 0.0) + abs_e
            bar_total_abs_exp[b_ms] = bar_total_abs_exp.get(b_ms, 0.0) + abs_e
            key = (b_ms, fname)
            bar_factor_abs_exp[key] = bar_factor_abs_exp.get(key, 0.0) + abs_e

        for (b_ms, fname), fac_abs in bar_factor_abs_exp.items():
            tot_abs = bar_total_abs_exp.get(b_ms, 0.0)
            if tot_abs > EPS:
                cost_contrib[fname] = cost_contrib.get(fname, 0.0) + (
                    bar_cost_frac_by_ms.get(b_ms, 0.0) * (fac_abs / tot_abs)
                )

    total_abs_exp = sum(abs_exp_sum.values())
    rows: list[FactorMarginalAttributionRow] = []
    for fname in all_factors:
        w_vals = [float(fit.factor_weights.get(fname, 0.0)) for fit in fold_fits]
        ic_vals = [
            float(fit.factor_mean_ic[fname]) for fit in fold_fits if fname in fit.factor_mean_ic
        ]
        icir_vals = [float(fit.factor_icir[fname]) for fit in fold_fits if fname in fit.factor_icir]

        mean_w = float(np.mean(w_vals)) if w_vals else 0.0
        std_w = float(np.std(w_vals, ddof=0)) if len(w_vals) >= 2 else 0.0
        mean_ic = float(np.mean(ic_vals)) if ic_vals else 0.0
        mean_icir = float(np.mean(icir_vals)) if icir_vals else 0.0
        mean_abs_exp = abs_exp_sum[fname] / float(max(n_oos_bars, 1))
        exp_share = abs_exp_sum[fname] / total_abs_exp if total_abs_exp > EPS else 0.0
        gross_ret = gross_contrib[fname]
        net_ret_est = gross_ret - cost_contrib[fname]

        rows.append(
            FactorMarginalAttributionRow(
                factor_name=fname,
                mean_weight=mean_w,
                weight_std=std_w,
                mean_train_ic=mean_ic,
                mean_train_icir=mean_icir,
                mean_abs_exposure=mean_abs_exp,
                exposure_share=exp_share,
                gross_marginal_return=gross_ret,
                net_marginal_return_est=net_ret_est,
            )
        )

    rows.sort(key=lambda r: abs(r.gross_marginal_return), reverse=True)
    return tuple(rows)
