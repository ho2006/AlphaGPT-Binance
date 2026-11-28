"""Optional PyTorch/CUDA FP64 batch evaluator for strictly causal Factor AST expressions.

This module is part of the optional `[research]` CUDA runtime boundary (ADR-0002).
Pure-CPU execution paths must never import this module or depend on PyTorch.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable, Sequence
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


def _torch_spec_present() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ValueError:
        return False


def _require_torch() -> TorchModule:
    if not _torch_spec_present():
        raise RuntimeError(_INSTALL_HINT)
    try:
        return importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc


def torch_backend_available() -> bool:
    """Return True when PyTorch is importable in the active environment."""
    if not _torch_spec_present():
        return False
    try:
        importlib.import_module("torch")
    except ModuleNotFoundError:
        return False
    return True


def cuda_backend_available() -> bool:
    """Return True when PyTorch is installed and an NVIDIA CUDA device is available."""
    if not torch_backend_available():
        return False
    torch = importlib.import_module("torch")
    return bool(torch.cuda.is_available())


def _ts_window_view_torch(
    torch: TorchModule,
    x: TorchTensor,
    window: int,
) -> tuple[TorchTensor, TorchTensor]:
    win = x.unfold(0, window, 1)
    all_valid = torch.isfinite(win).all(dim=-1)
    zero = x.new_zeros(())
    safe_win = torch.where(all_valid.unsqueeze(-1), win, zero)
    return safe_win, all_valid


def _op_ts_mean_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    mean = safe_win.mean(dim=-1)
    nan_val = x.new_full((), float("nan"))
    out[window - 1 :] = torch.where(all_valid, mean, nan_val)
    return out


def _op_ts_std_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    mean = safe_win.mean(dim=-1, keepdim=True)
    diff = safe_win - mean
    var = (diff * diff).sum(dim=-1) / float(window - 1)
    std = torch.sqrt(torch.clamp(var, min=0.0))
    nan_val = x.new_full((), float("nan"))
    out[window - 1 :] = torch.where(all_valid, std, nan_val)
    return out


def _op_ts_zscore_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    mean = safe_win.mean(dim=-1, keepdim=True)
    diff = safe_win - mean
    var = (diff * diff).sum(dim=-1) / float(window - 1)
    std = torch.sqrt(torch.clamp(var, min=0.0))
    curr = safe_win[..., -1]
    zero = x.new_zeros(())
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))
    has_std = std > EPS
    safe_std = torch.where(has_std, std, one)
    z = torch.where(has_std, (curr - mean.squeeze(-1)) / safe_std, zero)
    out[window - 1 :] = torch.where(all_valid, z, nan_val)
    return out


def _op_ts_delta_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = torch.isfinite(curr) & torch.isfinite(prev)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    diff = torch.where(valid, curr, zero) - torch.where(valid, prev, zero)
    out[window:] = torch.where(valid & torch.isfinite(diff), diff, nan_val)
    return out


def _op_ts_pct_change_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) <= window:
        return out
    curr = x[window:]
    prev = x[:-window]
    valid = torch.isfinite(curr) & torch.isfinite(prev) & (torch.abs(prev) > EPS)
    zero = x.new_zeros(())
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))
    safe_curr = torch.where(valid, curr, zero)
    safe_prev = torch.where(valid, prev, one)
    pct = (safe_curr - safe_prev) / safe_prev
    out[window:] = torch.where(valid & torch.isfinite(pct), pct, nan_val)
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
    nan_val = x.new_full((), float("nan"))
    out[window - 1 :] = torch.where(all_valid, rank, nan_val)
    return out


def _op_ts_ema_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    """Strictly causal FP64 EMA using O(log T) Hillis-Steele associative prefix scan."""
    t_len = int(x.shape[0])
    alpha = 2.0 / float(window + 1)
    one_minus_alpha = 1.0 - alpha

    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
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

    return torch.where(valid & torch.isfinite(b), b, nan_val)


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
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))

    sx = torch.where(all_valid.unsqueeze(-1), win_x, zero)
    sy = torch.where(all_valid.unsqueeze(-1), win_y, zero)

    dx = sx - sx.mean(dim=-1, keepdim=True)
    dy = sy - sy.mean(dim=-1, keepdim=True)
    inv_dof = 1.0 / float(window - 1)
    std_x = torch.sqrt(torch.clamp((dx * dx).sum(dim=-1) * inv_dof, min=0.0))
    std_y = torch.sqrt(torch.clamp((dy * dy).sum(dim=-1) * inv_dof, min=0.0))

    valid_corr = all_valid & (std_x > EPS) & (std_y > EPS)
    denom = torch.where(valid_corr, float(window - 1) * std_x * std_y, one)
    corr = torch.clamp((dx * dy).sum(dim=-1) / denom, min=-1.0, max=1.0)
    out[window - 1 :] = torch.where(valid_corr, corr, nan_val)
    return out


def _op_ts_skew_torch(torch: TorchModule, x: TorchTensor, window: int) -> TorchTensor:
    out = torch.full_like(x, float("nan"))
    if int(x.shape[0]) < window:
        return out
    safe_win, all_valid = _ts_window_view_torch(torch, x, window)
    dx = safe_win - safe_win.mean(dim=-1, keepdim=True)
    m2 = (dx * dx).mean(dim=-1)
    m3 = (dx * dx * dx).mean(dim=-1)
    std_pop = torch.sqrt(torch.clamp(m2, min=0.0))
    adj = math.sqrt(float(window * (window - 1))) / float(window - 2)
    zero = x.new_zeros(())
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))
    has_var = std_pop > EPS
    denom = torch.where(has_var, std_pop * std_pop * std_pop, one)
    skew = torch.where(has_var, adj * (m3 / denom), zero)
    out[window - 1 :] = torch.where(all_valid & torch.isfinite(skew), skew, nan_val)
    return out


def _op_cs_rank_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    t_len, n_cols = int(x.shape[0]), int(x.shape[1])
    valid = universe_mask & torch.isfinite(x)
    n_valid = valid.sum(dim=1)
    inf_val = x.new_full((), float("inf"))
    nan_val = x.new_full((), float("nan"))

    filled = torch.where(valid, x, inf_val)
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
        nan_val,
    )

    out = torch.empty_like(x)
    out.scatter_(1, order, sorted_scores)
    return out


def _op_cs_demean_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    valid = universe_mask & torch.isfinite(x)
    n_valid = valid.sum(dim=1, keepdim=True)
    row_ok = n_valid >= 2
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    safe_x = torch.where(valid, x, zero)
    denom = torch.where(row_ok, n_valid, torch.ones_like(n_valid)).to(torch.float64)
    mean = safe_x.sum(dim=1, keepdim=True) / denom
    return torch.where(valid & row_ok, safe_x - mean, nan_val)


def _op_cs_zscore_torch(
    torch: TorchModule,
    x: TorchTensor,
    universe_mask: TorchTensor,
) -> TorchTensor:
    valid = universe_mask & torch.isfinite(x)
    n_valid = valid.sum(dim=1, keepdim=True)
    row_ok = n_valid >= 2
    zero = x.new_zeros(())
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))
    safe_x = torch.where(valid, x, zero)
    denom_n = torch.where(row_ok, n_valid, torch.ones_like(n_valid)).to(torch.float64)
    mean = safe_x.sum(dim=1, keepdim=True) / denom_n
    diff = torch.where(valid, safe_x - mean, zero)
    denom_dof = torch.where(row_ok, n_valid - 1, torch.ones_like(n_valid)).to(torch.float64)
    var = (diff * diff).sum(dim=1, keepdim=True) / denom_dof
    std = torch.sqrt(torch.clamp(var, min=0.0))
    has_std = std > EPS
    safe_std = torch.where(has_std, std, one)
    z = torch.where(has_std, (safe_x - mean) / safe_std, zero)
    return torch.where(valid & row_ok, z, nan_val)


def _op_add_torch(torch: TorchModule, x: TorchTensor, y: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    res = torch.where(valid, x, zero) + torch.where(valid, y, zero)
    return torch.where(valid & torch.isfinite(res), res, nan_val)


def _op_sub_torch(torch: TorchModule, x: TorchTensor, y: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    res = torch.where(valid, x, zero) - torch.where(valid, y, zero)
    return torch.where(valid & torch.isfinite(res), res, nan_val)


def _op_mul_torch(torch: TorchModule, x: TorchTensor, y: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    res = torch.where(valid, x, zero) * torch.where(valid, y, zero)
    return torch.where(valid & torch.isfinite(res), res, nan_val)


def _op_safe_div_torch(torch: TorchModule, x: TorchTensor, y: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x) & torch.isfinite(y) & (torch.abs(y) > EPS)
    zero = x.new_zeros(())
    one = x.new_ones(())
    nan_val = x.new_full((), float("nan"))
    res = torch.where(valid, x, zero) / torch.where(valid, y, one)
    return torch.where(valid & torch.isfinite(res), res, nan_val)


def _op_abs_torch(torch: TorchModule, x: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    return torch.where(valid, torch.abs(torch.where(valid, x, zero)), nan_val)


def _op_sign_torch(torch: TorchModule, x: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    return torch.where(valid, torch.sign(torch.where(valid, x, zero)), nan_val)


def _op_log1p_torch(torch: TorchModule, x: TorchTensor) -> TorchTensor:
    valid = torch.isfinite(x)
    zero = x.new_zeros(())
    nan_val = x.new_full((), float("nan"))
    safe_x = torch.where(valid, x, zero)
    res = torch.sign(safe_x) * torch.log1p(torch.abs(safe_x))
    return torch.where(valid & torch.isfinite(res), res, nan_val)


def _op_clip_torch(
    torch: TorchModule,
    x: TorchTensor,
    lower: float,
    upper: float,
) -> TorchTensor:
    valid = torch.isfinite(x)
    lower_val = x.new_full((), lower)
    nan_val = x.new_full((), float("nan"))
    safe_x = torch.where(valid, x, lower_val)
    return torch.where(valid, torch.clamp(safe_x, min=lower, max=upper), nan_val)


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
    "add": lambda t, _n, a, _m: _op_add_torch(t, a[0], a[1]),
    "sub": lambda t, _n, a, _m: _op_sub_torch(t, a[0], a[1]),
    "mul": lambda t, _n, a, _m: _op_mul_torch(t, a[0], a[1]),
    "safe_div": lambda t, _n, a, _m: _op_safe_div_torch(t, a[0], a[1]),
    "abs": lambda t, _n, a, _m: _op_abs_torch(t, a[0]),
    "sign": lambda t, _n, a, _m: _op_sign_torch(t, a[0]),
    "log1p": lambda t, _n, a, _m: _op_log1p_torch(t, a[0]),
    "clip": lambda t, n, a, _m: _op_clip_torch(
        t, a[0], n.get_float_param("lower"), n.get_float_param("upper")
    ),
}


def _eval_node_torch(
    torch: TorchModule,
    node: FactorNode,
    field_tensors: dict[str, TorchTensor],
    universe_mask: TorchTensor,
    shape: tuple[int, int],
    device: Any,
    cache: dict[FactorNode, TorchTensor],
) -> TorchTensor:
    cached = cache.get(node)
    if cached is not None:
        return cached

    result: TorchTensor
    if isinstance(node, FieldNode):
        raw = field_tensors[node.name]
        nan_val = raw.new_full((), float("nan"))
        result = torch.where(torch.isfinite(raw), raw, nan_val)
    elif isinstance(node, ConstNode):
        result = torch.full(shape, node.value, dtype=torch.float64, device=device)
    else:
        handler = _TORCH_OP_HANDLERS.get(node.op)
        if handler is None:
            raise FactorEvaluationError(f"Unsupported operator in CUDA evaluator: {node.op!r}")
        arg_tensors = tuple(
            _eval_node_torch(torch, arg, field_tensors, universe_mask, shape, device, cache)
            for arg in node.args
        )
        result = handler(torch, node, arg_tensors, universe_mask)

    cache[node] = result
    return result


def evaluate_factors_cuda(
    exprs: Sequence[FactorNode | str],
    panel: FactorPanel,
    *,
    device: str = "cuda",
    mask_output: bool = True,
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
        cache: dict[FactorNode, TorchTensor] = {}

        for idx, node in enumerate(nodes):
            raw_out = _eval_node_torch(
                torch,
                node,
                field_tensors,
                mask_tensor,
                (t_len, n_syms),
                torch_device,
                cache,
            )
            final_tensor = (
                torch.where(mask_tensor & torch.isfinite(raw_out), raw_out, nan_val)
                if mask_output
                else raw_out
            )
            out[idx] = np.asarray(final_tensor.detach().cpu().numpy(), dtype=np.float64)

    return out


def evaluate_factor_cuda(
    expr: FactorNode | str,
    panel: FactorPanel,
    *,
    device: str = "cuda",
    mask_output: bool = True,
) -> FloatArray:
    """Evaluate one causal Factor AST in FP64 on PyTorch CUDA (or CPU device)."""
    batch = evaluate_factors_cuda((expr,), panel, device=device, mask_output=mask_output)
    result: FloatArray = batch[0]
    return result
