"""Optional PyTorch/CUDA FP64 batch evaluator for strictly causal Factor AST expressions.

This module is part of the optional `[research]` CUDA runtime boundary (ADR-0002).
Pure-CPU execution paths must never import this module or depend on PyTorch.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from alphagpt_binance.factors.ast import (
    EPS,
    ConstNode,
    FactorEvaluationError,
    FactorNode,
    FieldNode,
    OpNode,
    parse_factor,
)
from alphagpt_binance.factors.panel import FactorPanel

FloatArray = npt.NDArray[np.float64]
TorchTensor = Any
TorchModule = Any

_INSTALL_HINT = (
    "Optional PyTorch [research] dependency is missing or lacks CUDA support. "
    "On Windows with NVIDIA CUDA, install the matching CUDA PyTorch wheel from "
    "https://download.pytorch.org/whl/cu128 (or https://download.pytorch.org/whl/cu130) "
    "first, then run: pip install -e '.[research]'"
)


def _try_import_torch() -> TorchModule | None:
    try:
        if importlib.util.find_spec("torch") is None:
            return None
        return importlib.import_module("torch")
    except (ModuleNotFoundError, ValueError):
        return None


def _require_torch() -> TorchModule:
    torch = _try_import_torch()
    if torch is None:
        raise RuntimeError(_INSTALL_HINT)
    return torch


def torch_backend_available() -> bool:
    """Return True when PyTorch is importable in the active environment."""
    return _try_import_torch() is not None


def cuda_backend_available() -> bool:
    """Return True when PyTorch is installed and an NVIDIA CUDA device is available."""
    torch = _try_import_torch()
    return torch is not None and bool(torch.cuda.is_available())


def _ts_window_view_torch(
    torch: TorchModule,
    x: TorchTensor,
    window: int,
) -> tuple[TorchTensor, TorchTensor]:
    win = x.unfold(0, window, 1)
    all_valid = torch.isfinite(win).all(dim=-1)
    safe_win = torch.where(all_valid.unsqueeze(-1), win, x.new_zeros(()))
    return safe_win, all_valid


def _ts_dispersion_tolerance_torch(
    torch: TorchModule,
    safe_win: TorchTensor,
) -> tuple[TorchTensor, TorchTensor]:
    """Scale-relative constant-window mask and dispersion tolerance matching CPU NumPy."""
    win_max = safe_win.amax(dim=-1)
    win_min = safe_win.amin(dim=-1)
    tol = EPS * torch.clamp(torch.abs(safe_win).amax(dim=-1), min=1.0)
    is_const = (win_max - win_min) <= tol
    return is_const, tol


def _ts_mean_std_torch(
    torch: TorchModule,
    safe_win: TorchTensor,
    window: int,
) -> tuple[TorchTensor, TorchTensor, TorchTensor, TorchTensor]:
    mean = safe_win.mean(dim=-1)
    diff = safe_win - mean.unsqueeze(-1)
    var = (diff * diff).sum(dim=-1) / float(window - 1)
    is_const, tol = _ts_dispersion_tolerance_torch(torch, safe_win)
    raw_std = torch.sqrt(torch.clamp(var, min=0.0))
    std = torch.where(is_const, safe_win.new_zeros(()), raw_std)
    return mean, std, is_const, tol


def _op_ts_mean_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    out[window - 1 :] = torch.where(all_valid, safe_win.mean(dim=-1), x.new_full((), float("nan")))
    return out


def _op_ts_std_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    _mean, std, _is_const, _tol = _ts_mean_std_torch(torch, safe_win, window)
    out[window - 1 :] = torch.where(all_valid, std, x.new_full((), float("nan")))
    return out


def _op_ts_zscore_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    mean, std, is_const, tol = _ts_mean_std_torch(torch, safe_win, window)
    curr = safe_win[..., -1]
    has_std = (~is_const) & (std > tol)
    safe_std = torch.where(has_std, std, x.new_ones(()))
    z = torch.where(has_std, (curr - mean) / safe_std, x.new_zeros(()))
    out[window - 1 :] = torch.where(all_valid, z, x.new_full((), float("nan")))
    return out


def _op_ts_delta_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = torch.isfinite(curr) & torch.isfinite(prev)
    zero = x.new_zeros(())
    diff = torch.where(valid, curr, zero) - torch.where(valid, prev, zero)
    out[window:] = torch.where(valid & torch.isfinite(diff), diff, x.new_full((), float("nan")))
    return out


def _op_ts_pct_change_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = torch.isfinite(curr) & torch.isfinite(prev) & (torch.abs(prev) > EPS)
    safe_curr = torch.where(valid, curr, x.new_zeros(()))
    safe_prev = torch.where(valid, prev, x.new_ones(()))
    pct = (safe_curr - safe_prev) / safe_prev
    out[window:] = torch.where(valid & torch.isfinite(pct), pct, x.new_full((), float("nan")))
    return out


def _op_ts_rank_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    curr = safe_win[..., -1:]
    less = (safe_win < curr).sum(dim=-1, dtype=torch.float64)
    equal = (safe_win == curr).sum(dim=-1, dtype=torch.float64)
    rank = (less + 0.5 * (equal - 1.0)) / float(window - 1)
    out[window - 1 :] = torch.where(all_valid, rank, x.new_full((), float("nan")))
    return out


def _op_ts_ema_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    """Strictly causal FP64 EMA using O(log T) Hillis-Steele associative prefix scan."""
    t_len = int(x.shape[0])
    alpha = 2.0 / float(window + 1)
    one_minus_alpha = 1.0 - alpha

    zero = x.new_zeros(())
    valid = torch.isfinite(x)
    prev_valid = torch.zeros_like(valid)
    if t_len > 1:
        prev_valid[1:] = valid[:-1]
    cont = valid & prev_valid
    start = valid & (~prev_valid)
    safe_x = torch.where(valid, x, zero)

    a = torch.where(cont, x.new_full((), one_minus_alpha), zero)
    b = torch.where(start, safe_x, torch.where(cont, alpha * safe_x, zero))

    stride = 1
    while stride < t_len:
        new_a = a[stride:] * a[:-stride]
        new_b = a[stride:] * b[:-stride] + b[stride:]
        a = torch.cat((a[:stride], new_a), dim=0)
        b = torch.cat((b[:stride], new_b), dim=0)
        stride <<= 1

    return torch.where(valid & torch.isfinite(b), b, x.new_full((), float("nan")))


def _op_ts_corr_torch(
    torch: TorchModule,
    x: TorchTensor,
    y: TorchTensor,
    window: int,
) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    win_x = x.unfold(0, window, 1)
    win_y = y.unfold(0, window, 1)
    all_valid = torch.isfinite(win_x).all(dim=-1) & torch.isfinite(win_y).all(dim=-1)
    zero = x.new_zeros(())
    sx = torch.where(all_valid.unsqueeze(-1), win_x, zero)
    sy = torch.where(all_valid.unsqueeze(-1), win_y, zero)

    mean_x, std_x, is_const_x, tol_x = _ts_mean_std_torch(torch, sx, window)
    mean_y, std_y, is_const_y, tol_y = _ts_mean_std_torch(torch, sy, window)
    dx = sx - mean_x.unsqueeze(-1)
    dy = sy - mean_y.unsqueeze(-1)

    valid_corr = all_valid & (~is_const_x) & (~is_const_y) & (std_x > tol_x) & (std_y > tol_y)
    denom = torch.where(valid_corr, float(window - 1) * std_x * std_y, x.new_ones(()))
    corr = torch.clamp((dx * dy).sum(dim=-1) / denom, min=-1.0, max=1.0)
    out[window - 1 :] = torch.where(valid_corr, corr, x.new_full((), float("nan")))
    return out


def _op_ts_skew_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    is_const, tol = _ts_dispersion_tolerance_torch(torch, safe_win)
    dx = safe_win - safe_win.mean(dim=-1, keepdim=True)
    m2 = (dx * dx).mean(dim=-1)
    m3 = (dx * dx * dx).mean(dim=-1)
    std_pop = torch.sqrt(torch.clamp(m2, min=0.0))
    adj = math.sqrt(float(window * (window - 1))) / float(window - 2)
    has_var = (~is_const) & (std_pop > tol)
    denom = torch.where(has_var, std_pop * std_pop * std_pop, x.new_ones(()))
    skew = torch.where(has_var, adj * (m3 / denom), x.new_zeros(()))
    out[window - 1 :] = torch.where(
        all_valid & torch.isfinite(skew), skew, x.new_full((), float("nan"))
    )
    return out


def _op_cs_rank_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    t_len, n_cols = int(x.shape[0]), int(x.shape[1])
    valid = universe_mask & torch.isfinite(x)
    n_valid = valid.sum(dim=1)

    filled = torch.where(valid, x, x.new_full((), float("inf")))
    sorted_vals, order = torch.sort(filled, dim=1, stable=True)

    pos = (
        torch.arange(n_cols, dtype=torch.int64, device=x.device).unsqueeze(0).expand(t_len, n_cols)
    )
    is_new_start = torch.ones((t_len, n_cols), dtype=torch.bool, device=x.device)
    if n_cols > 1:
        is_new_start[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    zero_i64 = torch.zeros((), dtype=torch.int64, device=x.device)
    group_start = torch.cummax(torch.where(is_new_start, pos, zero_i64), dim=1).values

    is_new_end = torch.ones((t_len, n_cols), dtype=torch.bool, device=x.device)
    if n_cols > 1:
        is_new_end[:, :-1] = sorted_vals[:, :-1] != sorted_vals[:, 1:]
    last_i64 = torch.full((), n_cols - 1, dtype=torch.int64, device=x.device)
    end_candidates = torch.where(is_new_end, pos, last_i64)
    group_end = torch.cummin(torch.flip(end_candidates, dims=(1,)), dim=1).values
    group_end = torch.flip(group_end, dims=(1,))

    avg_rank = 0.5 * (group_start.to(torch.float64) + group_end.to(torch.float64))
    valid_sorted = pos < n_valid.unsqueeze(1)
    row_ok = n_valid >= 2
    denom = (
        torch.where(row_ok, n_valid - 1, torch.ones_like(n_valid)).to(torch.float64).unsqueeze(1)
    )
    sorted_scores = torch.where(
        valid_sorted & row_ok.unsqueeze(1),
        2.0 * avg_rank / denom - 1.0,
        x.new_full((), float("nan")),
    )

    out = torch.empty_like(x)
    out.scatter_(1, order, sorted_scores)
    return out


def _cs_valid_mean_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> tuple[TorchTensor, TorchTensor, TorchTensor, TorchTensor, TorchTensor]:
    valid = universe_mask & torch.isfinite(x)
    n_valid = valid.sum(dim=1, keepdim=True)
    row_ok = n_valid >= 2
    safe_x = torch.where(valid, x, x.new_zeros(()))
    denom = torch.where(row_ok, n_valid, torch.ones_like(n_valid)).to(torch.float64)
    mean = safe_x.sum(dim=1, keepdim=True) / denom
    return valid, n_valid, row_ok, safe_x, mean


def _op_cs_demean_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    valid, _n_valid, row_ok, safe_x, mean = _cs_valid_mean_torch(torch, x, universe_mask)
    return torch.where(valid & row_ok, safe_x - mean, x.new_full((), float("nan")))


def _op_cs_zscore_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    valid, n_valid, row_ok, safe_x, mean = _cs_valid_mean_torch(torch, x, universe_mask)
    zero = x.new_zeros(())
    diff = torch.where(valid, safe_x - mean, zero)
    denom_dof = torch.where(row_ok, n_valid - 1, torch.ones_like(n_valid)).to(torch.float64)
    var = (diff * diff).sum(dim=1, keepdim=True) / denom_dof
    std = torch.sqrt(torch.clamp(var, min=0.0))

    row_max = torch.where(valid, x, x.new_full((), float("-inf"))).amax(dim=1, keepdim=True)
    row_min = torch.where(valid, x, x.new_full((), float("inf"))).amin(dim=1, keepdim=True)
    row_max_abs = torch.where(valid, torch.abs(safe_x), zero).amax(dim=1, keepdim=True)
    tol = EPS * torch.clamp(row_max_abs, min=1.0)
    is_const = row_ok & ((row_max - row_min) <= tol)

    has_std = row_ok & (~is_const) & (std > tol)
    safe_std = torch.where(has_std, std, x.new_ones(()))
    z = torch.where(has_std, (safe_x - mean) / safe_std, zero)
    return torch.where(valid & row_ok, z, x.new_full((), float("nan")))


def _apply_binary_finite_torch(
    torch: TorchModule,
    x: TorchTensor,
    y: TorchTensor,
    fn: Callable[[TorchTensor, TorchTensor], TorchTensor],
) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y)
    zero = x.new_zeros(())
    res = fn(torch.where(valid, x, zero), torch.where(valid, y, zero))
    return torch.where(valid & torch.isfinite(res), res, x.new_full((), float("nan")))


def _apply_unary_finite_torch(
    torch: TorchModule,
    x: TorchTensor,
    fn: Callable[[TorchTensor], TorchTensor],
) -> TorchTensor:
    valid = torch.isfinite(x)
    res = fn(torch.where(valid, x, x.new_zeros(())))
    return torch.where(valid & torch.isfinite(res), res, x.new_full((), float("nan")))


def _op_safe_div_torch(torch: TorchModule, x: TorchTensor, y: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y) & (torch.abs(y) > EPS)
    res = torch.where(valid, x, x.new_zeros(())) / torch.where(valid, y, x.new_ones(()))
    return torch.where(valid & torch.isfinite(res), res, x.new_full((), float("nan")))


def _op_log1p_torch(torch: TorchModule, x: TorchTensor) -> TorchTensor:
    return _apply_unary_finite_torch(
        torch, x, lambda sx: torch.sign(sx) * torch.log1p(torch.abs(sx))
    )


def _op_clip_torch(
    torch: TorchModule,
    x: TorchTensor,
    lower: float,
    upper: float,
) -> TorchTensor:
    valid = torch.isfinite(x)
    safe_x = torch.where(valid, x, x.new_full((), lower))
    return torch.where(
        valid, torch.clamp(safe_x, min=lower, max=upper), x.new_full((), float("nan"))
    )


_TorchOpHandler = Callable[[TorchModule, OpNode, tuple[TorchTensor, ...], TorchTensor], TorchTensor]

_TORCH_OP_HANDLERS: dict[str, _TorchOpHandler] = {
    "ts_mean": lambda t, n, a, _m: _op_ts_mean_torch(t, a[0], n.get_int_param("window")),
    "ts_std": lambda t, n, a, _m: _op_ts_std_torch(t, a[0], n.get_int_param("window")),
    "ts_zscore": lambda t, n, a, _m: _op_ts_zscore_torch(t, a[0], n.get_int_param("window")),
    "ts_delta": lambda t, n, a, _m: _op_ts_delta_torch(t, a[0], n.get_int_param("window")),
    "ts_pct_change": lambda t, n, a, _m: _op_ts_pct_change_torch(
        t, a[0], n.get_int_param("window")
    ),
    "ts_rank": lambda t, n, a, _m: _op_ts_rank_torch(t, a[0], n.get_int_param("window")),
    "ts_ema": lambda t, n, a, _m: _op_ts_ema_torch(t, a[0], n.get_int_param("window")),
    "ts_corr": lambda t, n, a, _m: _op_ts_corr_torch(t, a[0], a[1], n.get_int_param("window")),
    "ts_skew": lambda t, n, a, _m: _op_ts_skew_torch(t, a[0], n.get_int_param("window")),
    "cs_rank": lambda t, _n, a, m: _op_cs_rank_torch(t, a[0], m),
    "cs_zscore": lambda t, _n, a, m: _op_cs_zscore_torch(t, a[0], m),
    "cs_demean": lambda t, _n, a, m: _op_cs_demean_torch(t, a[0], m),
    "add": lambda t, _n, a, _m: _apply_binary_finite_torch(t, a[0], a[1], t.add),
    "sub": lambda t, _n, a, _m: _apply_binary_finite_torch(t, a[0], a[1], t.sub),
    "mul": lambda t, _n, a, _m: _apply_binary_finite_torch(t, a[0], a[1], t.mul),
    "safe_div": lambda t, _n, a, _m: _op_safe_div_torch(t, a[0], a[1]),
    "abs": lambda t, _n, a, _m: _apply_unary_finite_torch(t, a[0], t.abs),
    "sign": lambda t, _n, a, _m: _apply_unary_finite_torch(t, a[0], t.sign),
    "log1p": lambda t, _n, a, _m: _op_log1p_torch(t, a[0]),
    "clip": lambda t, n, a, _m: _op_clip_torch(
        t, a[0], n.get_float_param("lower"), n.get_float_param("upper")
    ),
}


@dataclass(slots=True)
class _TorchEvalContext:
    torch: TorchModule
    field_tensors: dict[str, TorchTensor]
    universe_mask: TorchTensor
    shape: tuple[int, int]
    device: Any
    cache: dict[FactorNode, TorchTensor]


def _eval_node_torch(ctx: _TorchEvalContext, node: FactorNode) -> TorchTensor:
    cached = ctx.cache.get(node)
    if cached is not None:
        return cached

    torch = ctx.torch
    result: TorchTensor
    if isinstance(node, FieldNode):
        raw = ctx.field_tensors[node.name]
        result = torch.where(torch.isfinite(raw), raw, raw.new_full((), float("nan")))
    elif isinstance(node, ConstNode):
        result = torch.full(ctx.shape, node.value, dtype=torch.float64, device=ctx.device)
    else:
        handler = _TORCH_OP_HANDLERS.get(node.op)
        if handler is None:
            raise FactorEvaluationError(f"Unsupported operator in CUDA evaluator: {node.op!r}")
        arg_tensors = tuple(_eval_node_torch(ctx, arg) for arg in node.args)
        result = handler(torch, node, arg_tensors, ctx.universe_mask)

    ctx.cache[node] = result
    return result


def evaluate_factors_cuda(
    exprs: Sequence[FactorNode | str],
    panel: FactorPanel,
    *,
    device: str = "cuda",
) -> FloatArray:
    """Batch-evaluate K causal Factor ASTs in FP64 on PyTorch CUDA (or CPU device)."""
    torch = _require_torch()
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not bool(torch.cuda.is_available()):
        raise RuntimeError(
            "Requested CUDA Factor evaluation, but torch.cuda.is_available() is False. "
            + _INSTALL_HINT
        )

    t_len, n_syms = panel.shape
    if not exprs:
        return np.empty((0, t_len, n_syms), dtype=np.float64)

    nodes = [parse_factor(item) if isinstance(item, str) else item for item in exprs]
    needed_fields: set[str] = set()
    for node in nodes:
        needed_fields.update(node.referenced_fields())

    # Validate all referenced fields upfront before transferring tensors to device.
    raw_fields = {name: panel.get_field(name) for name in sorted(needed_fields)}

    out = np.empty((len(nodes), t_len, n_syms), dtype=np.float64)
    with torch.no_grad():
        field_tensors: dict[str, TorchTensor] = {
            name: torch.as_tensor(
                np.array(arr, dtype=np.float64, copy=True),
                dtype=torch.float64,
                device=torch_device,
            )
            for name, arr in raw_fields.items()
        }
        mask_tensor = torch.as_tensor(
            np.array(panel.universe_mask, dtype=bool, copy=True),
            dtype=torch.bool,
            device=torch_device,
        )
        nan_val = torch.full((), float("nan"), dtype=torch.float64, device=torch_device)
        ctx = _TorchEvalContext(
            torch=torch,
            field_tensors=field_tensors,
            universe_mask=mask_tensor,
            shape=(t_len, n_syms),
            device=torch_device,
            cache={},
        )

        for idx, node in enumerate(nodes):
            raw_out = _eval_node_torch(ctx, node)
            final_tensor = torch.where(mask_tensor & torch.isfinite(raw_out), raw_out, nan_val)
            out[idx] = np.asarray(final_tensor.detach().cpu().numpy(), dtype=np.float64)

    return out


def evaluate_factor_cuda(
    expr: FactorNode | str,
    panel: FactorPanel,
    *,
    device: str = "cuda",
) -> FloatArray:
    """Evaluate one causal Factor AST in FP64 on PyTorch CUDA (or CPU device)."""
    batch = evaluate_factors_cuda((expr,), panel, device=device)
    result: FloatArray = batch[0]
    return result
