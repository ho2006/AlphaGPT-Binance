"""Net-of-Funding-Settlement forward labels and interpretable rolling Factor combiners."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from alphagpt_binance.data.models import HOUR_MS
from alphagpt_binance.execution.broker import FundingSettlementInput
from alphagpt_binance.factors.ast import EPS
from alphagpt_binance.factors.panel import FactorPanel

CombinerMethod = Literal["icir", "ridge", "elastic_net", "turnover_aware"]
COMBINER_METHODS: tuple[CombinerMethod, ...] = ("icir", "ridge", "elastic_net", "turnover_aware")


@dataclass(frozen=True, slots=True)
class ForwardLabelResult:
    """Forward holding-period net returns (net of Funding Settlement) and demeaned labels."""

    horizon_hours: int
    net_returns: npt.NDArray[np.float64]
    demeaned_labels: npt.NDArray[np.float64]
    label_end_bar_ms: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CombinerConfig:
    """Configuration for interpretable train-only rolling Factor weight estimation."""

    method: CombinerMethod = "ridge"
    label_horizon_hours: int = 24
    l2_alpha: float = 1.0
    l1_ratio: float = 0.5
    turnover_penalty: float = 0.05
    factor_turnover_penalty: float = 0.10
    min_ic_observations: int = 12
    max_iter: int = 300
    tol: float = 1e-8
    score_clip: float | None = 3.0
    min_abs_weight: float = 1e-4

    def __post_init__(self) -> None:
        if self.method not in COMBINER_METHODS:
            raise ValueError(f"Unsupported combiner method {self.method!r}")
        if self.label_horizon_hours < 1:
            raise ValueError(f"label_horizon_hours must be >= 1, got {self.label_horizon_hours}")
        if not math.isfinite(self.l2_alpha) or self.l2_alpha < 0.0:
            raise ValueError(f"l2_alpha must be finite and >= 0, got {self.l2_alpha}")
        if not math.isfinite(self.l1_ratio) or not (0.0 <= self.l1_ratio <= 1.0):
            raise ValueError(f"l1_ratio must lie in [0, 1], got {self.l1_ratio}")
        if not math.isfinite(self.turnover_penalty) or self.turnover_penalty < 0.0:
            raise ValueError(f"turnover_penalty must be >= 0, got {self.turnover_penalty}")
        if not math.isfinite(self.factor_turnover_penalty) or self.factor_turnover_penalty < 0.0:
            raise ValueError(
                f"factor_turnover_penalty must be >= 0, got {self.factor_turnover_penalty}"
            )
        if self.min_ic_observations < 2:
            raise ValueError(f"min_ic_observations must be >= 2, got {self.min_ic_observations}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if not math.isfinite(self.tol) or self.tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {self.tol}")
        if self.score_clip is not None and (
            not math.isfinite(self.score_clip) or self.score_clip <= 0.0
        ):
            raise ValueError(f"score_clip must be > 0 or None, got {self.score_clip}")
        if not math.isfinite(self.min_abs_weight) or self.min_abs_weight < 0.0:
            raise ValueError(f"min_abs_weight must be >= 0, got {self.min_abs_weight}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "label_horizon_hours": self.label_horizon_hours,
            "l2_alpha": self.l2_alpha,
            "l1_ratio": self.l1_ratio,
            "turnover_penalty": self.turnover_penalty,
            "factor_turnover_penalty": self.factor_turnover_penalty,
            "min_ic_observations": self.min_ic_observations,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "score_clip": self.score_clip,
            "min_abs_weight": self.min_abs_weight,
        }


@dataclass(frozen=True, slots=True)
class FoldFactorFit:
    """Train-only fitted Factor weights, standardization statistics, and IC diagnostics."""

    method: CombinerMethod
    factor_weights: dict[str, float]
    factor_mean_ic: dict[str, float]
    factor_icir: dict[str, float]
    factor_turnover: dict[str, float]
    scaler_means: dict[str, float]
    scaler_stds: dict[str, float]
    n_train_bars: int
    n_train_samples: int
    fallback_equal_weight: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "factor_weights": dict(self.factor_weights),
            "factor_mean_ic": dict(self.factor_mean_ic),
            "factor_icir": dict(self.factor_icir),
            "factor_turnover": dict(self.factor_turnover),
            "scaler_means": dict(self.scaler_means),
            "scaler_stds": dict(self.scaler_stds),
            "n_train_bars": self.n_train_bars,
            "n_train_samples": self.n_train_samples,
            "fallback_equal_weight": self.fallback_equal_weight,
        }


def rasterize_bar_funding(
    *,
    t_len: int,
    symbols: tuple[str, ...],
    funding_schedule: Mapping[int, Sequence[FundingSettlementInput]],
) -> npt.NDArray[np.float64]:
    """Rasterize scheduled Funding Settlement rates into a `[T, N]` per-bar rate matrix."""
    sym_to_col = {sym: idx for idx, sym in enumerate(symbols)}
    bar_funding = np.zeros((t_len, len(symbols)), dtype=np.float64)
    for bar_idx, events in funding_schedule.items():
        if 0 <= bar_idx < t_len:
            for ev in events:
                col = sym_to_col.get(ev.symbol)
                if col is not None and math.isfinite(ev.funding_rate):
                    bar_funding[bar_idx, col] += float(ev.funding_rate)
    return bar_funding


def compute_forward_net_labels(
    panel: FactorPanel,
    funding_schedule: Mapping[int, Sequence[FundingSettlementInput]],
    *,
    horizon_hours: int,
) -> ForwardLabelResult:
    """Compute cross-sectionally demeaned forward returns net of Funding Settlement."""
    if horizon_hours < 1:
        raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours}")

    bars_ms = panel.decision_bars_ms
    t_len, n_syms = panel.shape
    close = panel.get_field("close")
    mask = panel.universe_mask

    # Sum Funding Settlement rates per bar index (settled in `(bars[t-1], bars[t]]`).
    bar_funding = rasterize_bar_funding(
        t_len=t_len,
        symbols=panel.symbols,
        funding_schedule=funding_schedule,
    )
    cumsum_funding = np.cumsum(bar_funding, axis=0)

    horizon_ms = int(horizon_hours) * HOUR_MS
    label_end_bar_ms = bars_ms + horizon_ms
    target_idx = np.searchsorted(bars_ms, label_end_bar_ms, side="left")

    net_returns = np.full((t_len, n_syms), np.nan, dtype=np.float64)
    demeaned = np.full((t_len, n_syms), np.nan, dtype=np.float64)

    for t in range(t_len):
        end_idx = int(target_idx[t])
        if end_idx >= t_len or int(bars_ms[end_idx]) != int(label_end_bar_ms[t]):
            continue
        valid = (
            mask[t]
            & np.isfinite(close[t])
            & np.isfinite(close[end_idx])
            & (close[t] > 0.0)
            & (close[end_idx] > 0.0)
        )
        if not bool(np.any(valid)):
            continue
        price_ret = (close[end_idx, valid] / close[t, valid]) - 1.0
        # Binance USD-M: positive funding_rate means longs pay shorts -> subtract for long return.
        funding_drag = cumsum_funding[end_idx, valid] - cumsum_funding[t, valid]
        row_net = price_ret - funding_drag
        net_returns[t, valid] = row_net
        if int(np.count_nonzero(valid)) >= 2:
            demeaned[t, valid] = row_net - float(np.mean(row_net))

    return ForwardLabelResult(
        horizon_hours=horizon_hours,
        net_returns=net_returns,
        demeaned_labels=demeaned,
        label_end_bar_ms=label_end_bar_ms,
    )


def _rank_1d(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute average-tie ranks for a finite 1D array in pure NumPy."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def _spearman_corr_1d(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    if x.size < 3:
        return math.nan
    rx = _rank_1d(x)
    ry = _rank_1d(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if not math.isfinite(denom) or denom <= EPS:
        return math.nan
    return float(np.sum(dx * dy) / denom)


def cross_sectional_zscore_matrix(
    raw: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool_],
    *,
    clip: float | None,
) -> npt.NDArray[np.float64]:
    """Vectorized cross-sectional z-score per row across active contracts."""
    valid = mask & np.isfinite(raw)
    counts = np.sum(valid, axis=1)
    safe = np.where(valid, raw, 0.0)
    denom_cnt = np.maximum(counts, 1).astype(np.float64)
    means = np.sum(safe, axis=1) / denom_cnt
    centered = np.where(valid, raw - means[:, None], 0.0)
    stds = np.sqrt(np.sum(centered * centered, axis=1) / denom_cnt)
    normed = np.where(
        (counts >= 2)[:, None] & valid,
        np.where(
            stds[:, None] > EPS, centered / np.where(stds[:, None] > EPS, stds[:, None], 1.0), 0.0
        ),
        np.nan,
    )
    if clip is not None:
        normed = np.where(np.isfinite(normed), np.clip(normed, -clip, clip), np.nan)
    return normed


def compute_signal_turnover(
    z_sampled: npt.NDArray[np.float64],
    sampled_mask: npt.NDArray[np.bool_],
) -> float:
    """Return mean per-step cross-sectional z-score change across consecutive sampled bars."""
    if z_sampled.shape[0] < 2:
        return 0.0
    z_prev = z_sampled[:-1]
    z_cur = z_sampled[1:]
    pair_valid = sampled_mask[:-1] & sampled_mask[1:] & np.isfinite(z_prev) & np.isfinite(z_cur)
    pair_counts = np.sum(pair_valid, axis=1)
    has_pair = pair_counts > 0
    if not bool(np.any(has_pair)):
        return 0.0
    diffs = np.where(pair_valid, np.abs(z_cur - z_prev), 0.0)
    row_means = np.sum(diffs[has_pair], axis=1) / pair_counts[has_pair].astype(np.float64)
    return float(np.mean(row_means))


def _soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def _solve_ridge(
    x_mat: npt.NDArray[np.float64],
    y_vec: npt.NDArray[np.float64],
    *,
    l2_alpha: float,
) -> npt.NDArray[np.float64]:
    n_obs, k_dim = x_mat.shape
    gram = (x_mat.T @ x_mat) / float(n_obs)
    rhs = (x_mat.T @ y_vec) / float(n_obs)
    gram_reg = gram + max(l2_alpha, 1e-8) * np.eye(k_dim, dtype=np.float64)
    return np.asarray(np.linalg.solve(gram_reg, rhs), dtype=np.float64)


def _solve_proximal_cd(
    x_mat: npt.NDArray[np.float64],
    y_vec: npt.NDArray[np.float64],
    *,
    l2_diag: npt.NDArray[np.float64],
    l1_penalty: float,
    anchor: npt.NDArray[np.float64],
    max_iter: int,
    tol: float,
) -> npt.NDArray[np.float64]:
    """Solve convex QP + shifted L1 penalty via deterministic cyclic coordinate descent.

    Minimizes:
        (1 / (2n)) ||X w - y||_2^2 + 0.5 * sum_k (l2_diag[k] * w_k^2)
        + l1_penalty * ||w - anchor||_1
    """
    n_obs, k_dim = x_mat.shape
    gram = (x_mat.T @ x_mat) / float(n_obs)
    rhs = (x_mat.T @ y_vec) / float(n_obs)
    diag = np.diag(gram) + np.maximum(l2_diag, 1e-10)

    w = anchor.copy()
    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(k_dim):
            old_wj = float(w[j])
            # b_j = rhs[j] - sum_{m != j} gram[j, m] * w[m]
            b_j = float(rhs[j] - float(np.dot(gram[j], w)) + gram[j, j] * old_wj)
            a_j = float(diag[j])
            p_j = float(anchor[j])
            u_j = _soft_threshold(b_j - a_j * p_j, l1_penalty) / a_j
            new_wj = p_j + u_j
            w[j] = new_wj
            delta = abs(new_wj - old_wj)
            if delta > max_delta:
                max_delta = delta
        if max_delta <= tol:
            break
    return w


def _normalize_weights(
    factor_names: tuple[str, ...],
    raw_weights: npt.NDArray[np.float64],
    *,
    min_abs_weight: float,
) -> tuple[dict[str, float], bool]:
    cleaned = np.where(np.isfinite(raw_weights), raw_weights, 0.0)
    total_abs = float(np.sum(np.abs(cleaned)))
    if total_abs <= EPS:
        eq = 1.0 / len(factor_names)
        return {name: eq for name in factor_names}, True

    normed = cleaned / total_abs
    if min_abs_weight > 0.0:
        kept = np.where(np.abs(normed) >= min_abs_weight, normed, 0.0)
        kept_sum = float(np.sum(np.abs(kept)))
        if kept_sum > EPS:
            normed = kept / kept_sum
    return {name: float(normed[idx]) for idx, name in enumerate(factor_names)}, False


def fit_factor_combiner(
    *,
    factor_matrices: Mapping[str, npt.NDArray[np.float64]],
    demeaned_labels: npt.NDArray[np.float64],
    universe_mask: npt.NDArray[np.bool_],
    config: CombinerConfig,
    prev_weights: Mapping[str, float] | None = None,
    sample_stride: int = 1,
) -> FoldFactorFit:
    """Fit an interpretable Factor combiner strictly on a purged+embargoed training slice."""
    if not factor_matrices:
        raise ValueError("factor_matrices must contain at least one Factor")
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")

    factor_names = tuple(factor_matrices.keys())
    k_dim = len(factor_names)
    t_len, n_syms = demeaned_labels.shape
    if universe_mask.shape != (t_len, n_syms):
        raise ValueError("universe_mask shape does not match demeaned_labels shape")

    z_factors: list[npt.NDArray[np.float64]] = []
    factor_mean_ic: dict[str, float] = {}
    factor_icir: dict[str, float] = {}
    factor_turnover: dict[str, float] = {}
    scaler_means: dict[str, float] = {}
    scaler_stds: dict[str, float] = {}

    row_indices = np.arange(0, t_len, sample_stride, dtype=np.int64)
    sampled_mask = universe_mask[row_indices]
    sampled_labels = demeaned_labels[row_indices]
    sampled_finite_y = sampled_mask & np.isfinite(sampled_labels)
    valid_row_counts = np.sum(sampled_finite_y, axis=1)

    for fname in factor_names:
        raw = factor_matrices[fname]
        if raw.shape != (t_len, n_syms):
            raise ValueError(f"Factor {fname!r} shape {raw.shape} != {(t_len, n_syms)}")
        z_sampled = cross_sectional_zscore_matrix(
            raw[row_indices], sampled_mask, clip=config.score_clip
        )
        z_factors.append(z_sampled)

        # Compute train-only per-factor Rank IC, ICIR, and signal turnover on sampled rows.
        both_valid = sampled_finite_y & np.isfinite(z_sampled)
        both_counts = np.sum(both_valid, axis=1)
        ic_rows = np.flatnonzero(both_counts >= 3)
        ics: list[float] = []
        for r_idx in ic_rows:
            vmask = both_valid[r_idx]
            ic = _spearman_corr_1d(z_sampled[r_idx, vmask], sampled_labels[r_idx, vmask])
            if math.isfinite(ic):
                ics.append(ic)
        if len(ics) >= config.min_ic_observations:
            ic_arr = np.asarray(ics, dtype=np.float64)
            mean_ic = float(np.mean(ic_arr))
            std_ic = float(np.std(ic_arr, ddof=1))
            icir = mean_ic / std_ic if std_ic > EPS else 0.0
        elif ics:
            mean_ic = float(np.mean(ics))
            icir = 0.0
        else:
            mean_ic = 0.0
            icir = 0.0
        factor_mean_ic[fname] = mean_ic
        factor_icir[fname] = icir
        factor_turnover[fname] = compute_signal_turnover(z_sampled, sampled_mask)

        finite_vals = z_sampled[sampled_mask & np.isfinite(z_sampled)]
        if finite_vals.size >= 2:
            scaler_means[fname] = float(np.mean(finite_vals))
            s_std = float(np.std(finite_vals, ddof=0))
            scaler_stds[fname] = s_std if s_std > EPS else 1.0
        else:
            scaler_means[fname] = 0.0
            scaler_stds[fname] = 1.0

    # Vectorized design-matrix assembly strictly from sampled training rows with >=2 labeled assets.
    stacked_z = np.stack(z_factors, axis=-1)  # [T_s, N, K]
    row_ok = valid_row_counts >= 2
    has_any_factor = np.any(np.isfinite(stacked_z), axis=-1)
    cell_ok = sampled_finite_y & row_ok[:, None] & has_any_factor
    valid_train_bars = int(np.count_nonzero(np.any(cell_ok, axis=1)))

    if not bool(np.any(cell_ok)):
        eq_weights, _ = _normalize_weights(
            factor_names,
            np.zeros(k_dim, dtype=np.float64),
            min_abs_weight=config.min_abs_weight,
        )
        return FoldFactorFit(
            method=config.method,
            factor_weights=eq_weights,
            factor_mean_ic=factor_mean_ic,
            factor_icir=factor_icir,
            factor_turnover=factor_turnover,
            scaler_means=scaler_means,
            scaler_stds=scaler_stds,
            n_train_bars=0,
            n_train_samples=0,
            fallback_equal_weight=True,
        )

    x_raw = stacked_z[cell_ok]  # [n_samples, K]
    mean_vec = np.array([scaler_means[fname] for fname in factor_names], dtype=np.float64)
    std_vec_fit = np.array([scaler_stds[fname] for fname in factor_names], dtype=np.float64)
    x_mat = (np.where(np.isfinite(x_raw), x_raw, 0.0) - mean_vec[None, :]) / std_vec_fit[None, :]
    y_vec = sampled_labels[cell_ok]
    n_samples = int(y_vec.size)
    y_std = float(np.std(y_vec, ddof=0))
    y_norm = (y_vec - float(np.mean(y_vec))) / y_std if y_std > EPS else np.zeros_like(y_vec)

    if config.method == "icir":
        raw_w = np.array([factor_icir[fname] for fname in factor_names], dtype=np.float64)
    elif config.method == "ridge":
        raw_w = _solve_ridge(x_mat, y_norm, l2_alpha=config.l2_alpha)
    elif config.method == "elastic_net":
        l1_pen = config.l2_alpha * config.l1_ratio
        l2_pen = config.l2_alpha * (1.0 - config.l1_ratio)
        raw_w = _solve_proximal_cd(
            x_mat,
            y_norm,
            l2_diag=np.full(k_dim, l2_pen, dtype=np.float64),
            l1_penalty=l1_pen,
            anchor=np.zeros(k_dim, dtype=np.float64),
            max_iter=config.max_iter,
            tol=config.tol,
        )
    else:
        # turnover_aware: penalizes high-turnover factors (tau_k * w_k^2) + fold weight churn.
        tau_vec = np.array([factor_turnover[fname] for fname in factor_names], dtype=np.float64)
        l2_diag = config.l2_alpha + config.factor_turnover_penalty * tau_vec
        if prev_weights is not None:
            anchor = np.array(
                [float(prev_weights.get(fname, 0.0)) for fname in factor_names],
                dtype=np.float64,
            )
            # Match anchor magnitude to unconstrained ridge norm so turnover_penalty
            # stays scale-invariant.
            ref_w = _solve_ridge(x_mat, y_norm, l2_alpha=max(config.l2_alpha, 1e-4))
            ref_scale = float(np.sum(np.abs(ref_w)))
            anchor_sum = float(np.sum(np.abs(anchor)))
            if anchor_sum > EPS and ref_scale > EPS:
                anchor = anchor * (ref_scale / anchor_sum)
            else:
                anchor = np.zeros(k_dim, dtype=np.float64)
        else:
            anchor = np.zeros(k_dim, dtype=np.float64)
        raw_w = _solve_proximal_cd(
            x_mat,
            y_norm,
            l2_diag=l2_diag,
            l1_penalty=config.turnover_penalty,
            anchor=anchor,
            max_iter=config.max_iter,
            tol=config.tol,
        )

    # Fold train-only standardization scale back into cross-sectional z-score weights so OOS
    # FactorPortfolioEngine scoring reproduces the exact fitted linear predictor without drift.
    if config.method != "icir":
        std_vec = np.array([scaler_stds[fname] for fname in factor_names], dtype=np.float64)
        raw_w = raw_w / np.maximum(std_vec, EPS)

    weights_dict, used_fallback = _normalize_weights(
        factor_names,
        raw_w,
        min_abs_weight=config.min_abs_weight,
    )
    return FoldFactorFit(
        method=config.method,
        factor_weights=weights_dict,
        factor_mean_ic=factor_mean_ic,
        factor_icir=factor_icir,
        factor_turnover=factor_turnover,
        scaler_means=scaler_means,
        scaler_stds=scaler_stds,
        n_train_bars=valid_train_bars,
        n_train_samples=n_samples,
        fallback_equal_weight=used_fallback,
    )
