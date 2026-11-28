"""Pure-CPU NumPy FP64 evaluator for strictly causal Factor AST expressions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from alphagpt_binance.factors.ast import (
    EPS,
    ConstNode,
    FactorEvaluationError,
    FactorNode,
    FactorSpec,
    FieldNode,
    OpNode,
    parse_factor,
)
from alphagpt_binance.factors.panel import FactorPanel

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def _sanitize_finite(arr: FloatArray) -> FloatArray:
    return np.where(np.isfinite(arr), arr, np.nan)


def _ts_window_view(x: FloatArray, window: int) -> tuple[FloatArray, BoolArray]:
    win = np.lib.stride_tricks.sliding_window_view(x, window_shape=window, axis=0)
    all_valid: BoolArray = np.all(np.isfinite(win), axis=-1)
    safe_win: FloatArray = np.where(all_valid[..., None], win, 0.0)
    return safe_win, all_valid


def _ts_dispersion_tolerance(safe_win: FloatArray) -> tuple[BoolArray, FloatArray]:
    """Scale-relative constant-window mask and dispersion tolerance immune to FP64 mean noise."""
    win_max = safe_win.max(axis=-1)
    win_min = safe_win.min(axis=-1)
    tol: FloatArray = EPS * np.maximum(1.0, np.abs(safe_win).max(axis=-1))
    is_const: BoolArray = (win_max - win_min) <= tol
    return is_const, tol


def _ts_mean_std(
    safe_win: FloatArray, window: int
) -> tuple[FloatArray, FloatArray, BoolArray, FloatArray]:
    mean: FloatArray = safe_win.mean(axis=-1)
    diff = safe_win - mean[..., None]
    var = (diff * diff).sum(axis=-1) / float(window - 1)
    is_const, tol = _ts_dispersion_tolerance(safe_win)
    raw_std = np.sqrt(np.maximum(var, 0.0))
    std: FloatArray = np.where(is_const, 0.0, raw_std)
    return mean, std, is_const, tol


def _op_ts_mean(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    safe_win, all_valid = _ts_window_view(x, window)
    out[window - 1 :] = np.where(all_valid, safe_win.mean(axis=-1), np.nan)
    return out


def _op_ts_std(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    safe_win, all_valid = _ts_window_view(x, window)
    _mean, std, _is_const, _tol = _ts_mean_std(safe_win, window)
    out[window - 1 :] = np.where(all_valid, std, np.nan)
    return out


def _op_ts_zscore(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    safe_win, all_valid = _ts_window_view(x, window)
    mean, std, is_const, tol = _ts_mean_std(safe_win, window)
    curr = safe_win[..., -1]
    has_std = (~is_const) & (std > tol)
    safe_std = np.where(has_std, std, 1.0)
    z = np.where(has_std, (curr - mean) / safe_std, 0.0)
    out[window - 1 :] = np.where(all_valid, z, np.nan)
    return out


def _op_ts_delta(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = np.isfinite(curr) & np.isfinite(prev)
    diff = np.where(valid, curr, 0.0) - np.where(valid, prev, 0.0)
    out[window:] = np.where(valid & np.isfinite(diff), diff, np.nan)
    return out


def _op_ts_pct_change(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = np.isfinite(curr) & np.isfinite(prev) & (np.abs(prev) > EPS)
    safe_curr = np.where(valid, curr, 0.0)
    safe_prev = np.where(valid, prev, 1.0)
    pct = (safe_curr - safe_prev) / safe_prev
    out[window:] = np.where(valid & np.isfinite(pct), pct, np.nan)
    return out


def _op_ts_rank(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    safe_win, all_valid = _ts_window_view(x, window)
    curr = safe_win[..., -1:]
    less = np.sum(safe_win < curr, axis=-1, dtype=np.float64)
    equal = np.sum(safe_win == curr, axis=-1, dtype=np.float64)
    rank = (less + 0.5 * (equal - 1.0)) / float(window - 1)
    out[window - 1 :] = np.where(all_valid, rank, np.nan)
    return out


def _op_ts_ema(x: FloatArray, window: int) -> FloatArray:
    """Strictly causal FP64 EMA using associative affine prefix scan (resets cleanly on NaN)."""
    t_len = x.shape[0]
    alpha = 2.0 / float(window + 1)
    one_minus_alpha = 1.0 - alpha

    valid = np.isfinite(x)
    prev_valid = np.zeros_like(valid)
    if t_len > 1:
        prev_valid[1:] = valid[:-1]
    cont = valid & prev_valid
    start = valid & (~prev_valid)
    safe_x = np.where(valid, x, 0.0)

    a = np.where(cont, one_minus_alpha, 0.0)
    b = np.where(start, safe_x, np.where(cont, alpha * safe_x, 0.0))

    stride = 1
    while stride < t_len:
        a_next = a.copy()
        b_next = b.copy()
        a_next[stride:] = a[stride:] * a[:-stride]
        b_next[stride:] = a[stride:] * b[:-stride] + b[stride:]
        a = a_next
        b = b_next
        stride <<= 1

    return np.where(valid & np.isfinite(b), b, np.nan)


def _op_ts_corr(x: FloatArray, y: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    win_x = np.lib.stride_tricks.sliding_window_view(x, window_shape=window, axis=0)
    win_y = np.lib.stride_tricks.sliding_window_view(y, window_shape=window, axis=0)
    all_valid = np.all(np.isfinite(win_x), axis=-1) & np.all(np.isfinite(win_y), axis=-1)
    sx = np.where(all_valid[..., None], win_x, 0.0)
    sy = np.where(all_valid[..., None], win_y, 0.0)

    mean_x, std_x, is_const_x, tol_x = _ts_mean_std(sx, window)
    mean_y, std_y, is_const_y, tol_y = _ts_mean_std(sy, window)
    dx = sx - mean_x[..., None]
    dy = sy - mean_y[..., None]

    valid_corr = all_valid & (~is_const_x) & (~is_const_y) & (std_x > tol_x) & (std_y > tol_y)
    denom = np.where(valid_corr, float(window - 1) * std_x * std_y, 1.0)
    corr = np.clip((dx * dy).sum(axis=-1) / denom, -1.0, 1.0)
    out[window - 1 :] = np.where(valid_corr, corr, np.nan)
    return out


def _op_ts_skew(x: FloatArray, window: int) -> FloatArray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.shape[0] < window:
        return out
    safe_win, all_valid = _ts_window_view(x, window)
    is_const, tol = _ts_dispersion_tolerance(safe_win)
    dx = safe_win - safe_win.mean(axis=-1, keepdims=True)
    m2 = (dx * dx).mean(axis=-1)
    m3 = (dx * dx * dx).mean(axis=-1)
    std_pop = np.sqrt(np.maximum(m2, 0.0))
    adj = math.sqrt(float(window * (window - 1))) / float(window - 2)
    has_var = (~is_const) & (std_pop > tol)
    denom = np.where(has_var, std_pop * std_pop * std_pop, 1.0)
    skew = np.where(has_var, adj * (m3 / denom), 0.0)
    out[window - 1 :] = np.where(all_valid & np.isfinite(skew), skew, np.nan)
    return out


def _op_cs_rank(x: FloatArray, universe_mask: BoolArray) -> FloatArray:
    t_len, n_cols = x.shape
    valid = universe_mask & np.isfinite(x)
    n_valid = valid.sum(axis=1)
    filled = np.where(valid, x, np.inf)
    order = np.argsort(filled, axis=1, kind="mergesort")
    sorted_vals = np.take_along_axis(filled, order, axis=1)

    pos = np.broadcast_to(np.arange(n_cols, dtype=np.int64), (t_len, n_cols))
    is_new_start = np.empty((t_len, n_cols), dtype=bool)
    is_new_start[:, 0] = True
    is_new_start[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    group_start = np.maximum.accumulate(np.where(is_new_start, pos, 0), axis=1)

    is_new_end = np.empty((t_len, n_cols), dtype=bool)
    is_new_end[:, -1] = True
    is_new_end[:, :-1] = sorted_vals[:, :-1] != sorted_vals[:, 1:]
    group_end = np.minimum.accumulate(
        np.where(is_new_end, pos, n_cols - 1)[:, ::-1],
        axis=1,
    )[:, ::-1]

    avg_rank = 0.5 * (group_start + group_end)
    valid_sorted = pos < n_valid[:, None]
    row_ok = n_valid >= 2
    denom = np.where(row_ok, n_valid - 1, 1).astype(np.float64)[:, None]
    sorted_scores = np.where(valid_sorted & row_ok[:, None], 2.0 * avg_rank / denom - 1.0, np.nan)

    out = np.empty((t_len, n_cols), dtype=np.float64)
    np.put_along_axis(out, order, sorted_scores, axis=1)
    return out


def _cs_valid_mean(
    x: FloatArray,
    universe_mask: BoolArray,
) -> tuple[BoolArray, npt.NDArray[np.intp], BoolArray, FloatArray, FloatArray]:
    valid = universe_mask & np.isfinite(x)
    n_valid = valid.sum(axis=1, keepdims=True)
    row_ok = n_valid >= 2
    safe_x = np.where(valid, x, 0.0)
    denom = np.where(row_ok, n_valid, 1).astype(np.float64)
    mean: FloatArray = safe_x.sum(axis=1, keepdims=True) / denom
    return valid, n_valid, row_ok, safe_x, mean


def _op_cs_demean(x: FloatArray, universe_mask: BoolArray) -> FloatArray:
    valid, _n_valid, row_ok, safe_x, mean = _cs_valid_mean(x, universe_mask)
    return np.where(valid & row_ok, safe_x - mean, np.nan)


def _op_cs_zscore(x: FloatArray, universe_mask: BoolArray) -> FloatArray:
    valid, n_valid, row_ok, safe_x, mean = _cs_valid_mean(x, universe_mask)
    diff = np.where(valid, safe_x - mean, 0.0)
    denom_dof = np.where(row_ok, n_valid - 1, 1).astype(np.float64)
    var = (diff * diff).sum(axis=1, keepdims=True) / denom_dof
    std = np.sqrt(np.maximum(var, 0.0))

    row_max = np.where(valid, x, -np.inf).max(axis=1, keepdims=True)
    row_min = np.where(valid, x, np.inf).min(axis=1, keepdims=True)
    row_max_abs = np.where(valid, np.abs(safe_x), 0.0).max(axis=1, keepdims=True)
    tol = EPS * np.maximum(1.0, row_max_abs)
    is_const = row_ok & ((row_max - row_min) <= tol)

    has_std = row_ok & (~is_const) & (std > tol)
    safe_std = np.where(has_std, std, 1.0)
    z = np.where(has_std, (safe_x - mean) / safe_std, 0.0)
    return np.where(valid & row_ok, z, np.nan)


def _apply_binary_finite(
    x: FloatArray,
    y: FloatArray,
    fn: Callable[[FloatArray, FloatArray], FloatArray],
) -> FloatArray:
    valid = np.isfinite(x) & np.isfinite(y)
    res = fn(np.where(valid, x, 0.0), np.where(valid, y, 0.0))
    return np.where(valid & np.isfinite(res), res, np.nan)


def _apply_unary_finite(x: FloatArray, fn: Callable[[FloatArray], FloatArray]) -> FloatArray:
    valid = np.isfinite(x)
    res = fn(np.where(valid, x, 0.0))
    return np.where(valid & np.isfinite(res), res, np.nan)


def _op_safe_div(x: FloatArray, y: FloatArray) -> FloatArray:
    valid = np.isfinite(x) & np.isfinite(y) & (np.abs(y) > EPS)
    res = np.where(valid, x, 0.0) / np.where(valid, y, 1.0)
    return np.where(valid & np.isfinite(res), res, np.nan)


def _op_log1p(x: FloatArray) -> FloatArray:
    """Signed log1p: sign(x) * ln(1 + |x|); coincides with ln(1 + x) for x >= 0."""
    return _apply_unary_finite(x, lambda sx: np.sign(sx) * np.log1p(np.abs(sx)))


def _op_clip(x: FloatArray, lower: float, upper: float) -> FloatArray:
    valid = np.isfinite(x)
    safe_x = np.where(valid, x, lower)
    return np.where(valid, np.clip(safe_x, lower, upper), np.nan)


_CpuOpHandler = Callable[[OpNode, tuple[FloatArray, ...], BoolArray], FloatArray]

_CPU_OP_HANDLERS: dict[str, _CpuOpHandler] = {
    "ts_mean": lambda n, a, _m: _op_ts_mean(a[0], n.get_int_param("window")),
    "ts_std": lambda n, a, _m: _op_ts_std(a[0], n.get_int_param("window")),
    "ts_zscore": lambda n, a, _m: _op_ts_zscore(a[0], n.get_int_param("window")),
    "ts_delta": lambda n, a, _m: _op_ts_delta(a[0], n.get_int_param("window")),
    "ts_pct_change": lambda n, a, _m: _op_ts_pct_change(a[0], n.get_int_param("window")),
    "ts_rank": lambda n, a, _m: _op_ts_rank(a[0], n.get_int_param("window")),
    "ts_ema": lambda n, a, _m: _op_ts_ema(a[0], n.get_int_param("window")),
    "ts_corr": lambda n, a, _m: _op_ts_corr(a[0], a[1], n.get_int_param("window")),
    "ts_skew": lambda n, a, _m: _op_ts_skew(a[0], n.get_int_param("window")),
    "cs_rank": lambda _n, a, m: _op_cs_rank(a[0], m),
    "cs_zscore": lambda _n, a, m: _op_cs_zscore(a[0], m),
    "cs_demean": lambda _n, a, m: _op_cs_demean(a[0], m),
    "add": lambda _n, a, _m: _apply_binary_finite(a[0], a[1], np.add),
    "sub": lambda _n, a, _m: _apply_binary_finite(a[0], a[1], np.subtract),
    "mul": lambda _n, a, _m: _apply_binary_finite(a[0], a[1], np.multiply),
    "safe_div": lambda _n, a, _m: _op_safe_div(a[0], a[1]),
    "abs": lambda _n, a, _m: _apply_unary_finite(a[0], np.abs),
    "sign": lambda _n, a, _m: _apply_unary_finite(a[0], np.sign),
    "log1p": lambda _n, a, _m: _op_log1p(a[0]),
    "clip": lambda n, a, _m: _op_clip(a[0], n.get_float_param("lower"), n.get_float_param("upper")),
}


def _eval_node_cpu(
    node: FactorNode,
    panel: FactorPanel,
    cache: dict[FactorNode, FloatArray],
) -> FloatArray:
    cached = cache.get(node)
    if cached is not None:
        return cached

    result: FloatArray
    if isinstance(node, FieldNode):
        result = _sanitize_finite(panel.get_field(node.name))
    elif isinstance(node, ConstNode):
        result = np.full(panel.shape, node.value, dtype=np.float64)
    else:
        handler = _CPU_OP_HANDLERS.get(node.op)
        if handler is None:
            raise FactorEvaluationError(f"Unsupported operator in CPU evaluator: {node.op!r}")
        arg_arrays = tuple(_eval_node_cpu(arg, panel, cache) for arg in node.args)
        result = handler(node, arg_arrays, panel.universe_mask)

    cache[node] = result
    return result


def _coerce_node(expr: FactorNode | str) -> FactorNode:
    return parse_factor(expr) if isinstance(expr, str) else expr


def evaluate_factor_cpu(expr: FactorNode | str, panel: FactorPanel) -> FloatArray:
    """Evaluate one causal Factor AST on a pure-CPU NumPy FP64 panel (Universe-masked)."""
    node = _coerce_node(expr)
    raw = _eval_node_cpu(node, panel, {})
    return np.where(panel.universe_mask & np.isfinite(raw), raw, np.nan)


def evaluate_factors_cpu(
    exprs: Sequence[FactorNode | str],
    panel: FactorPanel,
) -> FloatArray:
    """Batch-evaluate K causal Factor ASTs on CPU with shared subexpression memoization."""
    t_len, n_syms = panel.shape
    if not exprs:
        return np.empty((0, t_len, n_syms), dtype=np.float64)
    nodes = [_coerce_node(item) for item in exprs]
    cache: dict[FactorNode, FloatArray] = {}
    out = np.empty((len(nodes), t_len, n_syms), dtype=np.float64)
    for idx, node in enumerate(nodes):
        raw = _eval_node_cpu(node, panel, cache)
        out[idx] = np.where(panel.universe_mask & np.isfinite(raw), raw, np.nan)
    return out


def evaluate_factor_catalog(
    specs: Sequence[FactorSpec],
    panel: FactorPanel,
) -> dict[str, FloatArray]:
    """Evaluate a sequence of named FactorSpecs on CPU and return `{name: [T, N]}`."""
    batch = evaluate_factors_cpu([spec.expr for spec in specs], panel)
    return {spec.name: batch[idx] for idx, spec in enumerate(specs)}
