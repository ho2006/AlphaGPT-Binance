"""Deterministic CUDA/CPU evolutionary Factor discovery and orthogonal admission gate.

Implements ADR-0002 (optional CUDA batch acceleration with pure-CPU parity/fallback) and
ADR-0004 (deterministic seeded causal AST GP + systematic search without external LLM APIs).
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from alphagpt_binance.factors.ast import (
    CANONICAL_FIELDS,
    EPS,
    MAX_AST_DEPTH,
    OPERATOR_SPECS,
    ConstNode,
    FactorDepthError,
    FactorNode,
    FactorSpec,
    FactorValidationError,
    FieldNode,
    OpNode,
    factor_to_dict,
    format_factor,
)
from alphagpt_binance.factors.cpu import evaluate_factor_cpu, evaluate_factors_cpu
from alphagpt_binance.factors.cuda import cuda_backend_available, evaluate_factors_cuda
from alphagpt_binance.factors.panel import FactorPanel
from alphagpt_binance.factors.seeds import get_seed_factors
from alphagpt_binance.research.combiners import (
    compute_signal_turnover,
    cross_sectional_zscore_matrix,
)

DiscoveryBackend = Literal["auto", "cuda", "cpu"]
ResolvedBackend = Literal["cuda", "cpu"]
CandidateSource = Literal["seed", "systematic", "evolutionary"]
RejectionReason = Literal[
    "insufficient_observations",
    "low_abs_rank_ic",
    "low_abs_icir",
    "low_subperiod_consistency",
    "high_turnover",
    "prefix_invariance_failed",
    "cuda_cpu_parity_failed",
    "high_spearman_correlation",
    "pool_cap_reached",
]
CUDA_PARITY_ATOL: float = 1e-10

_UNARY_TS_OPS: tuple[str, ...] = (
    "ts_mean",
    "ts_std",
    "ts_zscore",
    "ts_delta",
    "ts_pct_change",
    "ts_rank",
    "ts_ema",
    "ts_skew",
)
_CS_OPS: tuple[str, ...] = ("cs_rank", "cs_zscore", "cs_demean")
_BINARY_ELEM_OPS: tuple[str, ...] = ("add", "sub", "mul", "safe_div")
_UNARY_ELEM_OPS: tuple[str, ...] = ("abs", "sign", "log1p", "clip")
_CLIP_BOUNDS: tuple[tuple[float, float], ...] = (
    (-1.0, 0.0),
    (0.0, 1.0),
    (-3.0, 3.0),
    (-2.0, 2.0),
)
_NON_STATIONARY_LEVEL_FIELDS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_buy_volume",
        "taker_buy_quote_volume",
        "mark_open",
        "mark_high",
        "mark_low",
        "mark_close",
        "index_open",
        "index_high",
        "index_low",
        "index_close",
        "open_interest",
        "open_interest_value",
    }
)
_DEFAULT_DISCOVERY_WINDOWS: tuple[int, ...] = (4, 12, 24, 48, 72, 168)
_SYSTEMATIC_CORE_FIELDS: tuple[str, ...] = (
    "close",
    "quote_volume",
    "funding_rate",
    "premium_close",
    "open_interest_value",
    "taker_buy_quote_volume",
    "taker_buy_sell_vol_ratio",
    "top_trader_account_ls_ratio",
    "top_trader_position_ls_ratio",
    "global_account_ls_ratio",
    "mark_close",
    "index_close",
)


@dataclass(frozen=True, slots=True)
class FactorAdmissionConfig:
    """Multi-stage single-Factor statistical gate and greedy orthogonalization thresholds."""

    min_abs_rank_ic: float = 0.005
    min_abs_icir: float = 0.05
    min_subperiod_sign_consistency: float = 0.60
    n_subperiods: int = 4
    max_factor_turnover: float = 1.50
    min_ic_observations: int = 12
    max_pairwise_spearman: float = 0.70
    min_admitted_factors: int = 8
    max_admitted_factors: int = 20
    relax_gate_if_below_min: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_abs_rank_ic) or self.min_abs_rank_ic < 0.0:
            raise ValueError(f"min_abs_rank_ic must be finite and >= 0, got {self.min_abs_rank_ic}")
        if not math.isfinite(self.min_abs_icir) or self.min_abs_icir < 0.0:
            raise ValueError(f"min_abs_icir must be finite and >= 0, got {self.min_abs_icir}")
        if not math.isfinite(self.min_subperiod_sign_consistency) or not (
            0.0 <= self.min_subperiod_sign_consistency <= 1.0
        ):
            raise ValueError(
                "min_subperiod_sign_consistency must lie in [0, 1], "
                f"got {self.min_subperiod_sign_consistency}"
            )
        if self.n_subperiods < 2:
            raise ValueError(f"n_subperiods must be >= 2, got {self.n_subperiods}")
        if not math.isfinite(self.max_factor_turnover) or self.max_factor_turnover <= 0.0:
            raise ValueError(
                f"max_factor_turnover must be finite and > 0, got {self.max_factor_turnover}"
            )
        if self.min_ic_observations < 3:
            raise ValueError(f"min_ic_observations must be >= 3, got {self.min_ic_observations}")
        if not math.isfinite(self.max_pairwise_spearman) or not (
            0.0 < self.max_pairwise_spearman <= 1.0
        ):
            raise ValueError(
                f"max_pairwise_spearman must lie in (0, 1], got {self.max_pairwise_spearman}"
            )
        if self.min_admitted_factors < 1:
            raise ValueError(f"min_admitted_factors must be >= 1, got {self.min_admitted_factors}")
        if self.max_admitted_factors < self.min_admitted_factors:
            raise ValueError(
                f"max_admitted_factors ({self.max_admitted_factors}) must be >= "
                f"min_admitted_factors ({self.min_admitted_factors})"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FactorDiscoveryConfig:
    """Configuration for deterministic CUDA/CPU evolutionary & systematic Factor discovery."""

    seed: int = 42
    backend: DiscoveryBackend = "auto"
    max_depth: int = MAX_AST_DEPTH
    population_size: int = 48
    generations: int = 5
    tournament_size: int = 4
    elite_fraction: float = 0.20
    crossover_rate: float = 0.55
    mutation_rate: float = 0.35
    include_systematic_search: bool = True
    systematic_max_candidates: int = 64
    complexity_penalty: float = 0.02
    include_seed_pool: bool = True
    candidate_fields: tuple[str, ...] | None = None
    windows: tuple[int, ...] = _DEFAULT_DISCOVERY_WINDOWS
    batch_size: int = 64
    verify_prefix_invariance: bool = True
    admission: FactorAdmissionConfig = field(default_factory=FactorAdmissionConfig)

    def __post_init__(self) -> None:
        if self.backend not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Unsupported discovery backend {self.backend!r}")
        if not (1 <= self.max_depth <= MAX_AST_DEPTH):
            raise ValueError(f"max_depth must lie in [1, {MAX_AST_DEPTH}], got {self.max_depth}")
        if self.population_size < 4:
            raise ValueError(f"population_size must be >= 4, got {self.population_size}")
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")
        if self.tournament_size < 2:
            raise ValueError(f"tournament_size must be >= 2, got {self.tournament_size}")
        if not math.isfinite(self.elite_fraction) or not (0.0 < self.elite_fraction < 1.0):
            raise ValueError(f"elite_fraction must lie in (0, 1), got {self.elite_fraction}")
        if not math.isfinite(self.crossover_rate) or not (0.0 <= self.crossover_rate <= 1.0):
            raise ValueError(f"crossover_rate must lie in [0, 1], got {self.crossover_rate}")
        if not math.isfinite(self.mutation_rate) or not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError(f"mutation_rate must lie in [0, 1], got {self.mutation_rate}")
        if self.systematic_max_candidates < 0:
            raise ValueError(
                f"systematic_max_candidates must be >= 0, got {self.systematic_max_candidates}"
            )
        if not math.isfinite(self.complexity_penalty) or self.complexity_penalty < 0.0:
            raise ValueError(
                f"complexity_penalty must be finite and >= 0, got {self.complexity_penalty}"
            )
        if self.candidate_fields is not None:
            cleaned = tuple(dict.fromkeys(self.candidate_fields))
            if not cleaned:
                raise ValueError("candidate_fields must be non-empty when provided")
            unknown = sorted(set(cleaned) - CANONICAL_FIELDS)
            if unknown:
                raise ValueError(
                    f"Unknown canonical field(s) in candidate_fields: {', '.join(unknown)}"
                )
            object.__setattr__(self, "candidate_fields", cleaned)
        if not self.windows:
            raise ValueError("windows must contain at least one positive integer")
        cleaned_wins = tuple(sorted(dict.fromkeys(int(w) for w in self.windows)))
        if any(w < 2 for w in cleaned_wins):
            raise ValueError(f"All discovery windows must be >= 2, got {cleaned_wins}")
        object.__setattr__(self, "windows", cleaned_wins)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "backend": self.backend,
            "max_depth": self.max_depth,
            "population_size": self.population_size,
            "generations": self.generations,
            "tournament_size": self.tournament_size,
            "elite_fraction": self.elite_fraction,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "include_systematic_search": self.include_systematic_search,
            "systematic_max_candidates": self.systematic_max_candidates,
            "complexity_penalty": self.complexity_penalty,
            "include_seed_pool": self.include_seed_pool,
            "candidate_fields": (
                list(self.candidate_fields) if self.candidate_fields is not None else None
            ),
            "windows": list(self.windows),
            "batch_size": self.batch_size,
            "verify_prefix_invariance": self.verify_prefix_invariance,
            "admission": self.admission.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CandidateFactorRecord:
    """Train-window diagnostic and admission decision record for one evaluated Factor."""

    name: str
    expression: str
    source: CandidateSource
    generation: int
    depth: int
    node_count: int
    operator_count: int
    mean_rank_ic: float
    icir: float
    subperiod_sign_consistency: float
    factor_turnover: float
    n_ic_observations: int
    fitness_score: float
    prefix_invariant: bool | None
    cuda_cpu_parity_ok: bool | None
    max_corr_with_admitted: float | None
    most_correlated_factor: str | None
    admitted: bool
    relaxed_backfill: bool
    rejection_reason: RejectionReason | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FoldDiscoverySummary:
    """Complete per-fold Factor discovery trial history, gate counts, and admitted pool."""

    fold_id: int
    seed: int
    backend_used: ResolvedBackend
    total_candidates_evaluated: int
    strict_gate_passed_count: int
    admitted_factors: tuple[FactorSpec, ...]
    candidates: tuple[CandidateFactorRecord, ...]
    rejection_counts: dict[str, int]
    max_admitted_pairwise_spearman: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "seed": self.seed,
            "backend_used": self.backend_used,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "strict_gate_passed_count": self.strict_gate_passed_count,
            "admitted_count": len(self.admitted_factors),
            "max_admitted_pairwise_spearman": self.max_admitted_pairwise_spearman,
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "admitted_factors": [
                {
                    "name": spec.name,
                    "category": spec.category,
                    "description": spec.description,
                    "expression": format_factor(spec.expr),
                    "depth": spec.expr.depth,
                    "factor": factor_to_dict(spec.expr),
                }
                for spec in self.admitted_factors
            ],
            "candidates": [record.to_dict() for record in self.candidates],
        }


@dataclass(frozen=True, slots=True)
class PromotedFactorDigest:
    """Aggregated cross-fold summary for one Factor promoted in at least one training fold."""

    name: str
    expression: str
    source: CandidateSource
    depth: int
    folds_promoted: int
    backfill_folds: int
    mean_train_ic: float
    mean_train_icir: float
    mean_subperiod_consistency: float
    mean_factor_turnover: float
    gross_marginal_return: float
    net_marginal_return_est: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DiscoveryReportSummary:
    """Run-level Factor discovery digest attached to ResearchResult and DSR accounting."""

    backend_used: ResolvedBackend
    seed: int
    max_depth: int
    max_pairwise_spearman: float
    total_trials_evaluated: int
    unique_candidate_expressions: int
    effective_trials_for_dsr: int
    fold_summaries: tuple[FoldDiscoverySummary, ...]
    promoted_factors: tuple[PromotedFactorDigest, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_used": self.backend_used,
            "seed": self.seed,
            "max_depth": self.max_depth,
            "max_pairwise_spearman": self.max_pairwise_spearman,
            "total_trials_evaluated": self.total_trials_evaluated,
            "unique_candidate_expressions": self.unique_candidate_expressions,
            "effective_trials_for_dsr": self.effective_trials_for_dsr,
            "promoted_factors": [item.to_dict() for item in self.promoted_factors],
            "folds": [fold.to_dict() for fold in self.fold_summaries],
        }


def canonical_discovered_factor_name(expr: FactorNode) -> str:
    """Return a deterministic valid identifier derived from the canonical Factor AST text."""
    digest = hashlib.sha256(format_factor(expr).encode("utf-8")).hexdigest()[:8]
    return f"gp_{digest}"


def derive_fold_discovery_seed(base_seed: int, fold_id: int) -> int:
    """Derive an independent deterministic integer seed for a specific Purged Walk-Forward fold."""
    raw = hashlib.sha256(f"{base_seed}:{fold_id}".encode()).digest()
    return int.from_bytes(raw[:8], "big")


def slice_factor_panel(
    panel: FactorPanel,
    *,
    start_idx: int,
    end_idx_incl: int,
) -> FactorPanel:
    """Return an isolated FactorPanel slice `[start_idx .. end_idx_incl]` with zero future rows."""
    t_len = panel.shape[0]
    if start_idx < 0 or end_idx_incl < start_idx or end_idx_incl >= t_len:
        raise ValueError(
            f"Invalid FactorPanel slice [{start_idx} .. {end_idx_incl}] for length {t_len}"
        )
    stop = end_idx_incl + 1
    return FactorPanel(
        decision_bars_ms=panel.decision_bars_ms[start_idx:stop],
        symbols=panel.symbols,
        fields={name: arr[start_idx:stop] for name, arr in panel.fields.items()},
        universe_mask=panel.universe_mask[start_idx:stop],
    )


def resolve_discovery_backend(backend: DiscoveryBackend) -> ResolvedBackend:
    """Resolve `auto`/`cuda`/`cpu` into an executable batch backend with clear CUDA error hints."""
    if backend == "cpu":
        return "cpu"
    if backend == "cuda":
        if not cuda_backend_available():
            raise RuntimeError(
                "Requested CUDA Factor discovery (`backend='cuda'`), but PyTorch CUDA is "
                "unavailable. On Windows with NVIDIA CUDA, install the matching CUDA PyTorch "
                "wheel from https://download.pytorch.org/whl/cu128 (or "
                "https://download.pytorch.org/whl/cu130) first, then run: "
                "pip install -e '.[research]'"
            )
        return "cuda"
    return "cuda" if cuda_backend_available() else "cpu"


def _rowwise_average_ranks(
    arr: npt.NDArray[np.float64],
    valid: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Compute vectorized row-wise average-tie ranks over finite valid cells."""
    r_len, n_cols = arr.shape
    filled = np.where(valid, arr, np.inf)
    order = np.argsort(filled, axis=1, kind="mergesort")
    row_idx = np.arange(r_len)[:, None]
    sorted_vals = filled[row_idx, order]

    pos = np.broadcast_to(np.arange(n_cols, dtype=np.int64)[None, :], (r_len, n_cols))
    is_start = np.ones((r_len, n_cols), dtype=bool)
    if n_cols > 1:
        is_start[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    group_start = np.maximum.accumulate(np.where(is_start, pos, 0), axis=1)

    is_end = np.ones((r_len, n_cols), dtype=bool)
    if n_cols > 1:
        is_end[:, :-1] = sorted_vals[:, :-1] != sorted_vals[:, 1:]
    end_cand = np.where(is_end, pos, n_cols - 1)
    group_end = np.minimum.accumulate(end_cand[:, ::-1], axis=1)[:, ::-1]

    avg_sorted = 0.5 * (group_start.astype(np.float64) + group_end.astype(np.float64))
    ranks = np.empty((r_len, n_cols), dtype=np.float64)
    ranks[row_idx, order] = avg_sorted
    return ranks


def _rowwise_spearman_corr(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    universe_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Compute per-Decision-Bar cross-sectional Spearman rank correlation across valid assets."""
    valid = universe_mask & np.isfinite(x) & np.isfinite(y)
    counts = np.sum(valid, axis=1)
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    eligible = np.flatnonzero(counts >= 3)
    if eligible.size == 0:
        return out

    x_sub = x[eligible]
    y_sub = y[eligible]
    v_sub = valid[eligible]
    cnt_f = counts[eligible].astype(np.float64)[:, None]

    rx = _rowwise_average_ranks(x_sub, v_sub)
    ry = _rowwise_average_ranks(y_sub, v_sub)
    mx = np.sum(np.where(v_sub, rx, 0.0), axis=1, keepdims=True) / cnt_f
    my = np.sum(np.where(v_sub, ry, 0.0), axis=1, keepdims=True) / cnt_f
    dx = np.where(v_sub, rx - mx, 0.0)
    dy = np.where(v_sub, ry - my, 0.0)

    num = np.sum(dx * dy, axis=1)
    denom = np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1))
    ok = np.isfinite(denom) & (denom > EPS)
    safe_denom = np.where(ok, denom, 1.0)
    rhos = np.where(ok, np.clip(num / safe_denom, -1.0, 1.0), np.nan)
    out[eligible] = rhos
    return out


def compute_pairwise_spearman(
    factor_a: npt.NDArray[np.float64],
    factor_b: npt.NDArray[np.float64],
    universe_mask: npt.NDArray[np.bool_],
) -> float:
    """Return mean cross-sectional Spearman rank correlation between two Factor matrices."""
    if factor_a.shape != factor_b.shape or factor_a.shape != universe_mask.shape:
        raise ValueError(
            f"Shape mismatch in compute_pairwise_spearman: "
            f"{factor_a.shape}, {factor_b.shape}, {universe_mask.shape}"
        )
    rhos = _rowwise_spearman_corr(factor_a, factor_b, universe_mask)
    finite = rhos[np.isfinite(rhos)]
    if finite.size == 0:
        return 0.0
    return float(np.clip(np.mean(finite), -1.0, 1.0))


def _compute_subperiod_sign_consistency(
    ic_series: npt.NDArray[np.float64],
    *,
    overall_mean_ic: float,
    n_subperiods: int,
) -> float:
    if ic_series.size < n_subperiods or abs(overall_mean_ic) <= EPS:
        return 0.0
    overall_sign = 1.0 if overall_mean_ic > 0.0 else -1.0
    chunks = np.array_split(ic_series, n_subperiods)
    non_empty = 0
    matched = 0
    for chunk in chunks:
        if chunk.size == 0:
            continue
        non_empty += 1
        chunk_mean = float(np.mean(chunk))
        if chunk_mean * overall_sign > EPS:
            matched += 1
    return float(matched) / float(non_empty) if non_empty > 0 else 0.0


def _build_prefix_mutated_panel(panel: FactorPanel) -> tuple[int, FactorPanel] | None:
    t_len = panel.shape[0]
    if t_len < 4:
        return None
    t_cut = max(1, (3 * t_len) // 4)
    if t_cut >= t_len - 1:
        t_cut = t_len - 2

    mut_fields: dict[str, npt.NDArray[np.float64]] = {}
    for name, arr in panel.fields.items():
        copied = arr.copy()
        copied[t_cut + 1 :, :] = np.where(
            np.isfinite(copied[t_cut + 1 :, :]),
            copied[t_cut + 1 :, :] * 7.5 + 123.45,
            456.78,
        )
        mut_fields[name] = copied
    mut_mask = panel.universe_mask.copy()
    mut_mask[t_cut + 1 :, :] = ~mut_mask[t_cut + 1 :, :]
    return t_cut, FactorPanel(
        decision_bars_ms=panel.decision_bars_ms,
        symbols=panel.symbols,
        fields=mut_fields,
        universe_mask=mut_mask,
    )


def verify_factor_prefix_invariance(
    expr: FactorNode,
    panel: FactorPanel,
    *,
    baseline_output: npt.NDArray[np.float64] | None = None,
    mutated_pair: tuple[int, FactorPanel] | None = None,
) -> bool:
    """Mechanically verify bit-for-bit causal prefix invariance strictly within `panel`."""
    if not expr.referenced_fields():
        return True
    pair = mutated_pair if mutated_pair is not None else _build_prefix_mutated_panel(panel)
    if pair is None:
        return True
    t_cut, mut_panel = pair
    out_orig = baseline_output if baseline_output is not None else evaluate_factor_cpu(expr, panel)
    out_mut = evaluate_factor_cpu(expr, mut_panel)
    return bool(np.array_equal(out_orig[: t_cut + 1, :], out_mut[: t_cut + 1, :], equal_nan=True))


def evaluate_single_factor_gate(
    *,
    name: str,
    expr: FactorNode,
    values: npt.NDArray[np.float64],
    demeaned_labels: npt.NDArray[np.float64],
    universe_mask: npt.NDArray[np.bool_],
    admission: FactorAdmissionConfig,
    source: CandidateSource,
    generation: int,
    complexity_penalty: float,
    sample_stride: int = 1,
) -> CandidateFactorRecord:
    """Score one candidate Factor strictly on training data and apply single-Factor gates."""
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")
    if values.shape != demeaned_labels.shape or values.shape != universe_mask.shape:
        raise ValueError("values, demeaned_labels, and universe_mask must share identical shape")

    row_indices = np.arange(0, values.shape[0], sample_stride, dtype=np.int64)
    sampled_vals = values[row_indices]
    sampled_labels = demeaned_labels[row_indices]
    sampled_mask = universe_mask[row_indices]

    z_sampled = cross_sectional_zscore_matrix(sampled_vals, sampled_mask, clip=3.0)
    rhos = _rowwise_spearman_corr(z_sampled, sampled_labels, sampled_mask)
    finite_ics = rhos[np.isfinite(rhos)]
    n_obs = int(finite_ics.size)

    if n_obs >= 2:
        mean_ic = float(np.mean(finite_ics))
        std_ic = float(np.std(finite_ics, ddof=1))
        icir = mean_ic / std_ic if std_ic > EPS else 0.0
    elif n_obs == 1:
        mean_ic = float(finite_ics[0])
        icir = 0.0
    else:
        mean_ic = 0.0
        icir = 0.0

    consistency = _compute_subperiod_sign_consistency(
        finite_ics,
        overall_mean_ic=mean_ic,
        n_subperiods=admission.n_subperiods,
    )
    turnover = compute_signal_turnover(z_sampled, sampled_mask)

    rejection: RejectionReason | None = None
    if n_obs < admission.min_ic_observations:
        rejection = "insufficient_observations"
    elif abs(mean_ic) < admission.min_abs_rank_ic:
        rejection = "low_abs_rank_ic"
    elif abs(icir) < admission.min_abs_icir:
        rejection = "low_abs_icir"
    elif consistency < admission.min_subperiod_sign_consistency:
        rejection = "low_subperiod_consistency"
    elif turnover > admission.max_factor_turnover:
        rejection = "high_turnover"

    if n_obs < 3:
        fitness = -1e9
    else:
        excess_turnover = max(0.0, turnover - admission.max_factor_turnover)
        parsimony = complexity_penalty * float(expr.operator_count) + (
            0.5 * complexity_penalty * float(max(0, expr.depth - 1))
        )
        fitness = (
            abs(icir) + 2.0 * abs(mean_ic) + 0.15 * consistency - parsimony - 0.25 * excess_turnover
        )

    return CandidateFactorRecord(
        name=name,
        expression=format_factor(expr),
        source=source,
        generation=generation,
        depth=expr.depth,
        node_count=expr.node_count,
        operator_count=expr.operator_count,
        mean_rank_ic=mean_ic,
        icir=icir,
        subperiod_sign_consistency=consistency,
        factor_turnover=turnover,
        n_ic_observations=n_obs,
        fitness_score=float(fitness),
        prefix_invariant=None,
        cuda_cpu_parity_ok=None,
        max_corr_with_admitted=None,
        most_correlated_factor=None,
        admitted=False,
        relaxed_backfill=False,
        rejection_reason=rejection,
    )


def _available_candidate_fields(
    panel: FactorPanel,
    requested_fields: tuple[str, ...] | None,
) -> tuple[str, ...]:
    candidates = (
        requested_fields
        if requested_fields is not None
        else tuple(sorted(panel.field_names & CANONICAL_FIELDS))
    )
    usable: list[str] = []
    for name in candidates:
        if name not in panel.field_names:
            continue
        arr = panel.get_field(name)
        valid_vals = arr[panel.universe_mask & np.isfinite(arr)]
        if valid_vals.size >= 10:
            usable.append(name)
    if not usable:
        raise ValueError("No usable finite market data fields available in training FactorPanel")
    return tuple(usable)


def _valid_windows_for_op(op_name: str, windows: tuple[int, ...]) -> tuple[int, ...]:
    min_win = OPERATOR_SPECS[op_name].min_window or 1
    valid = tuple(w for w in windows if w >= min_win)
    return valid if valid else (max(min_win, 2),)


def _is_non_degenerate_ast(node: FactorNode, *, max_depth: int) -> bool:
    if node.depth < 1 or node.depth > max_depth:
        return False
    if not node.referenced_fields():
        return False
    if isinstance(node, OpNode):
        # Reject trivial self-cancellation or double cross-sectional/abs wrapping.
        if node.op in ("sub", "safe_div", "ts_corr") and node.args[0] == node.args[1]:
            return False
        if node.op in _CS_OPS and isinstance(node.args[0], OpNode) and node.args[0].op in _CS_OPS:
            return False
        if (
            node.op in ("abs", "sign")
            and isinstance(node.args[0], OpNode)
            and node.args[0].op == node.op
        ):
            return False
    return True


def _generate_systematic_candidates(
    available_fields: tuple[str, ...],
    *,
    windows: tuple[int, ...],
    max_depth: int,
    max_candidates: int,
) -> list[FactorNode]:
    """Deterministically enumerate structured causal AST templates up to `max_depth`."""
    if max_candidates <= 0:
        return []

    prioritized = [f for f in _SYSTEMATIC_CORE_FIELDS if f in available_fields]
    for f in available_fields:
        if f not in prioritized:
            prioritized.append(f)

    short_wins = tuple(w for w in windows if w <= 24) or windows[:2]
    med_wins = tuple(w for w in windows if 12 <= w <= 72) or windows
    long_wins = tuple(w for w in windows if w >= 48) or windows[-2:]

    seen: set[str] = set()
    out: list[FactorNode] = []

    def _add(node: FactorNode) -> bool:
        if not _is_non_degenerate_ast(node, max_depth=max_depth):
            return False
        expr_str = format_factor(node)
        if expr_str in seen:
            return False
        seen.add(expr_str)
        out.append(node)
        return len(out) >= max_candidates

    # Depth 1 & 2 single-field normalized templates
    for field_name in prioritized:
        f_node = FieldNode(field_name)
        is_level = field_name in _NON_STATIONARY_LEVEL_FIELDS
        if not is_level and max_depth >= 1 and _add(OpNode("cs_rank", (f_node,))):
            return out
        for win in med_wins[:3]:
            z_node = OpNode("ts_zscore", (f_node,), (("window", win),))
            if max_depth >= 2 and _add(OpNode("cs_rank", (z_node,))):
                return out
            if is_level:
                pct_node = OpNode("ts_pct_change", (f_node,), (("window", win),))
                if max_depth >= 2 and _add(OpNode("cs_rank", (pct_node,))):
                    return out
                rk_node = OpNode("ts_rank", (f_node,), (("window", win),))
                if max_depth >= 2 and _add(OpNode("cs_rank", (rk_node,))):
                    return out
            else:
                mean_node = OpNode("ts_mean", (f_node,), (("window", win),))
                if max_depth >= 2 and _add(OpNode("cs_rank", (mean_node,))):
                    return out

    # Depth 3 cross-field & multi-horizon economic templates
    if max_depth >= 3:
        # EMA fast/slow ratios
        for field_name in prioritized[:6]:
            f_node = FieldNode(field_name)
            w_fast = short_wins[0]
            w_slow = long_wins[-1]
            if w_fast < w_slow:
                ratio = OpNode(
                    "safe_div",
                    (
                        OpNode("ts_ema", (f_node,), (("window", w_fast),)),
                        OpNode("ts_ema", (f_node,), (("window", w_slow),)),
                    ),
                )
                if _add(OpNode("cs_rank", (ratio,))):
                    return out

        # Log-scaled z-scores and realized volatility/skew
        for field_name in ("quote_volume", "open_interest_value", "taker_buy_sell_vol_ratio"):
            if field_name in available_fields:
                log_node = OpNode("log1p", (FieldNode(field_name),))
                for win in med_wins[:2]:
                    if _add(
                        OpNode("cs_rank", (OpNode("ts_zscore", (log_node,), (("window", win),)),))
                    ):
                        return out

        # Cross-field correlations and divergences
        pair_specs = (
            ("close", "quote_volume"),
            ("close", "open_interest_value"),
            ("close", "funding_rate"),
            ("quote_volume", "open_interest_value"),
            ("mark_close", "index_close"),
            ("taker_buy_quote_volume", "quote_volume"),
            ("top_trader_account_ls_ratio", "global_account_ls_ratio"),
        )
        for f1, f2 in pair_specs:
            if f1 in available_fields and f2 in available_fields:
                n1 = FieldNode(f1)
                n2 = FieldNode(f2)
                win = med_wins[0]
                if _add(OpNode("cs_rank", (OpNode("ts_corr", (n1, n2), (("window", win),)),))):
                    return out
                if _add(
                    OpNode(
                        "cs_rank",
                        (OpNode("ts_zscore", (OpNode("safe_div", (n1, n2)),), (("window", win),)),),
                    )
                ):
                    return out
                if _add(
                    OpNode(
                        "sub",
                        (
                            OpNode(
                                "cs_rank", (OpNode("ts_pct_change", (n1,), (("window", win),)),)
                            ),
                            OpNode(
                                "cs_rank", (OpNode("ts_pct_change", (n2,), (("window", win),)),)
                            ),
                        ),
                    )
                ):
                    return out

        # Contrarian funding/premium/LS-ratio signals
        for field_name in (
            "funding_rate",
            "premium_close",
            "top_trader_account_ls_ratio",
            "global_account_ls_ratio",
        ):
            if field_name in available_fields:
                for win in short_wins[:2]:
                    inv = OpNode(
                        "mul",
                        (
                            ConstNode(-1.0),
                            OpNode("ts_mean", (FieldNode(field_name),), (("window", win),)),
                        ),
                    )
                    if _add(OpNode("cs_rank", (inv,))):
                        return out

    return out


def _random_tree(
    rng: random.Random,
    available_fields: tuple[str, ...],
    windows: tuple[int, ...],
    *,
    target_depth: int,
    allow_cs: bool = True,
) -> FactorNode:
    """Generate a valid random causal AST node of exact or bounded depth `<= target_depth`."""
    if target_depth <= 0:
        return FieldNode(rng.choice(available_fields))

    if target_depth == 1:
        # Depth-1 operators applied directly to leaves
        op_pool = [*_UNARY_TS_OPS, "ts_corr", *_BINARY_ELEM_OPS, *_UNARY_ELEM_OPS]
        if allow_cs:
            op_pool.extend(_CS_OPS)
        op_name = rng.choice(op_pool)
        spec = OPERATOR_SPECS[op_name]
        if spec.arity == 1:
            child: FactorNode = FieldNode(rng.choice(available_fields))
            args: tuple[FactorNode, ...] = (child,)
        else:
            f1 = rng.choice(available_fields)
            other_fields = [f for f in available_fields if f != f1]
            if op_name in ("sub", "safe_div", "ts_corr") and other_fields:
                f2: FactorNode = FieldNode(rng.choice(other_fields))
            elif op_name == "mul" and rng.random() < 0.35:
                f2 = ConstNode(rng.choice((-1.0, 0.5, 2.0)))
            else:
                f2 = FieldNode(rng.choice(other_fields or list(available_fields)))
            args = (FieldNode(f1), f2)
        params = _sample_params_for_op(rng, op_name, windows)
        return OpNode(op=op_name, args=args, params=params)

    # Depth >= 2: optionally wrap in a cross-sectional operator at the root
    if allow_cs and rng.random() < 0.45:
        cs_op = rng.choice(_CS_OPS)
        inner = _random_tree(
            rng,
            available_fields,
            windows,
            target_depth=target_depth - 1,
            allow_cs=False,
        )
        return OpNode(op=cs_op, args=(inner,))

    op_pool = [*_UNARY_TS_OPS, "ts_corr", *_BINARY_ELEM_OPS, *_UNARY_ELEM_OPS]
    op_name = rng.choice(op_pool)
    spec = OPERATOR_SPECS[op_name]
    params = _sample_params_for_op(rng, op_name, windows)
    if spec.arity == 1:
        inner_depth = rng.randint(1, target_depth - 1)
        child = _random_tree(
            rng,
            available_fields,
            windows,
            target_depth=inner_depth,
            allow_cs=allow_cs and op_name not in _CS_OPS,
        )
        return OpNode(op=op_name, args=(child,), params=params)

    left_depth = rng.randint(0, target_depth - 1)
    right_depth = (
        target_depth - 1 if left_depth < target_depth - 1 else rng.randint(0, target_depth - 1)
    )
    left = _random_tree(rng, available_fields, windows, target_depth=left_depth, allow_cs=allow_cs)
    right = _random_tree(
        rng, available_fields, windows, target_depth=right_depth, allow_cs=allow_cs
    )
    if op_name in ("sub", "safe_div", "ts_corr") and left == right:
        right = _random_tree(
            rng, available_fields, windows, target_depth=max(0, right_depth), allow_cs=False
        )
        if left == right:
            other = [f for f in available_fields if f not in left.referenced_fields()]
            right = FieldNode(rng.choice(other or list(available_fields)))
    return OpNode(op=op_name, args=(left, right), params=params)


def _sample_params_for_op(
    rng: random.Random,
    op_name: str,
    windows: tuple[int, ...],
) -> tuple[tuple[str, int | float], ...]:
    spec = OPERATOR_SPECS[op_name]
    if not spec.param_specs:
        return ()
    if op_name == "clip":
        lower, upper = rng.choice(_CLIP_BOUNDS)
        return (("lower", lower), ("upper", upper))
    valid_wins = _valid_windows_for_op(op_name, windows)
    return (("window", rng.choice(valid_wins)),)


def _collect_paths(
    node: FactorNode, prefix: tuple[int, ...] = ()
) -> list[tuple[tuple[int, ...], FactorNode]]:
    items: list[tuple[tuple[int, ...], FactorNode]] = [(prefix, node)]
    if isinstance(node, OpNode):
        for idx, arg in enumerate(node.args):
            items.extend(_collect_paths(arg, (*prefix, idx)))
    return items


def _replace_at_path(
    root: FactorNode, path: tuple[int, ...], replacement: FactorNode
) -> FactorNode:
    if not path:
        return replacement
    if not isinstance(root, OpNode):
        return replacement
    idx = path[0]
    new_args = list(root.args)
    new_args[idx] = _replace_at_path(root.args[idx], path[1:], replacement)
    return OpNode(op=root.op, args=tuple(new_args), params=root.params)


def _crossover_trees(
    rng: random.Random,
    parent_a: FactorNode,
    parent_b: FactorNode,
    *,
    max_depth: int,
) -> FactorNode | None:
    paths_a = _collect_paths(parent_a)
    paths_b = _collect_paths(parent_b)
    for _ in range(8):
        path_a, _sub_a = rng.choice(paths_a)
        _path_b, sub_b = rng.choice(paths_b)
        if len(path_a) + sub_b.depth > max_depth:
            continue
        try:
            child = _replace_at_path(parent_a, path_a, sub_b)
        except (FactorDepthError, FactorValidationError):
            continue
        if _is_non_degenerate_ast(child, max_depth=max_depth):
            return child
    return None


def _mutate_tree(
    rng: random.Random,
    parent: FactorNode,
    available_fields: tuple[str, ...],
    windows: tuple[int, ...],
    *,
    max_depth: int,
) -> FactorNode | None:
    paths = _collect_paths(parent)
    for _ in range(8):
        path, sub = rng.choice(paths)
        remaining_depth = max_depth - len(path)
        if remaining_depth < 0:
            continue
        try:
            mode = rng.random()
            if isinstance(sub, FieldNode) and mode < 0.65:
                others = [f for f in available_fields if f != sub.name]
                replacement: FactorNode = FieldNode(rng.choice(others or list(available_fields)))
            elif isinstance(sub, OpNode) and sub.params and mode < 0.50:
                new_params = _sample_params_for_op(rng, sub.op, windows)
                replacement = OpNode(op=sub.op, args=sub.args, params=new_params)
            elif isinstance(sub, OpNode) and mode < 0.75:
                spec = OPERATOR_SPECS[sub.op]
                same_arity = [
                    name
                    for name, s in OPERATOR_SPECS.items()
                    if s.arity == spec.arity and name != sub.op
                ]
                if same_arity:
                    new_op = rng.choice(same_arity)
                    new_params = _sample_params_for_op(rng, new_op, windows)
                    replacement = OpNode(op=new_op, args=sub.args, params=new_params)
                else:
                    replacement = _random_tree(
                        rng, available_fields, windows, target_depth=min(remaining_depth, 2)
                    )
            else:
                new_depth = rng.randint(0, remaining_depth)
                replacement = _random_tree(
                    rng,
                    available_fields,
                    windows,
                    target_depth=new_depth,
                    allow_cs=(len(path) == 0),
                )
            child = _replace_at_path(parent, path, replacement)
        except (FactorDepthError, FactorValidationError):
            continue
        if _is_non_degenerate_ast(child, max_depth=max_depth) and child != parent:
            return child
    return None


def _batch_evaluate_expressions(
    exprs: Sequence[FactorNode],
    panel: FactorPanel,
    *,
    backend: ResolvedBackend,
    batch_size: int,
) -> list[npt.NDArray[np.float64]]:
    """Batch-evaluate candidate AST expressions on CUDA (FP64) or pure-CPU NumPy."""
    if not exprs:
        return []
    results: list[npt.NDArray[np.float64]] = []
    for start in range(0, len(exprs), batch_size):
        chunk = exprs[start : start + batch_size]
        if backend == "cuda":
            batch_arr = evaluate_factors_cuda(chunk, panel, device="cuda")
        else:
            batch_arr = evaluate_factors_cpu(chunk, panel)
        for idx in range(len(chunk)):
            results.append(batch_arr[idx])
    return results


@dataclass(frozen=True, slots=True)
class _CandidateProposal:
    spec: FactorSpec
    source: CandidateSource
    generation: int


@dataclass(slots=True)
class _EvaluatedCandidate:
    spec: FactorSpec
    record: CandidateFactorRecord
    sampled_values: npt.NDArray[np.float64]


def _wrap_evolutionary_proposals(
    nodes: Sequence[FactorNode],
    *,
    generation: int,
) -> list[_CandidateProposal]:
    return [
        _CandidateProposal(
            spec=FactorSpec(
                name=canonical_discovered_factor_name(node),
                expr=node,
                category="discovered_evolutionary",
                description=f"Evolutionary causal Factor (gen {generation}): {format_factor(node)}",
            ),
            source="evolutionary",
            generation=generation,
        )
        for node in nodes
    ]


def _candidate_rank_key(item: _EvaluatedCandidate) -> tuple[float, float, float, int, str]:
    rec = item.record
    return (
        rec.fitness_score,
        abs(rec.icir),
        abs(rec.mean_rank_ic),
        -rec.operator_count,
        rec.expression,
    )


def discover_factors_on_train_window(
    *,
    train_panel: FactorPanel,
    demeaned_labels: npt.NDArray[np.float64],
    config: FactorDiscoveryConfig,
    seed_factors: Sequence[FactorSpec] | None = None,
    sample_stride: int = 1,
    fold_id: int = 0,
) -> FoldDiscoverySummary:
    """Run deterministic evolutionary/systematic Factor discovery & orthogonal gate on train data.

    Strictly operates on `train_panel` and `demeaned_labels`; validation/test data must never
    be passed into this function.
    """
    if train_panel.shape != demeaned_labels.shape:
        raise ValueError(
            f"train_panel shape {train_panel.shape} != "
            f"demeaned_labels shape {demeaned_labels.shape}"
        )
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")

    resolved_backend = resolve_discovery_backend(config.backend)
    available_fields = _available_candidate_fields(train_panel, config.candidate_fields)
    rng = random.Random(config.seed)

    row_indices = np.arange(0, train_panel.shape[0], sample_stride, dtype=np.int64)
    sampled_mask = train_panel.universe_mask[row_indices]

    evaluated_by_expr: dict[str, _EvaluatedCandidate] = {}

    def _register_and_evaluate(
        proposals: Sequence[_CandidateProposal],
    ) -> list[_EvaluatedCandidate]:
        pending: list[_CandidateProposal] = []
        pending_expr_set: set[str] = set()
        for prop in proposals:
            if prop.spec.expr.depth > config.max_depth:
                continue
            if not prop.spec.expr.referenced_fields().issubset(train_panel.field_names):
                continue
            expr_str = format_factor(prop.spec.expr)
            if expr_str in evaluated_by_expr or expr_str in pending_expr_set:
                continue
            pending_expr_set.add(expr_str)
            pending.append(prop)

        if not pending:
            return []

        arrays = _batch_evaluate_expressions(
            [prop.spec.expr for prop in pending],
            train_panel,
            backend=resolved_backend,
            batch_size=config.batch_size,
        )
        added: list[_EvaluatedCandidate] = []
        for prop, values in zip(pending, arrays, strict=True):
            record = evaluate_single_factor_gate(
                name=prop.spec.name,
                expr=prop.spec.expr,
                values=values,
                demeaned_labels=demeaned_labels,
                universe_mask=train_panel.universe_mask,
                admission=config.admission,
                source=prop.source,
                generation=prop.generation,
                complexity_penalty=config.complexity_penalty,
                sample_stride=sample_stride,
            )
            entry = _EvaluatedCandidate(
                spec=prop.spec,
                record=record,
                sampled_values=np.array(values[row_indices], dtype=np.float64, copy=True),
            )
            evaluated_by_expr[record.expression] = entry
            added.append(entry)
        return added

    # 1. Seed Factor catalog (Generation 0)
    seed_pool: tuple[FactorSpec, ...] = ()
    if config.include_seed_pool:
        raw_seeds = tuple(seed_factors) if seed_factors is not None else get_seed_factors()
        seed_pool = tuple(
            spec
            for spec in raw_seeds
            if spec.expr.depth <= config.max_depth
            and spec.expr.referenced_fields().issubset(train_panel.field_names)
        )
        _register_and_evaluate(
            [_CandidateProposal(spec=spec, source="seed", generation=0) for spec in seed_pool]
        )

    # 2. Systematic AST enumeration (Generation 0)
    if config.include_systematic_search and config.systematic_max_candidates > 0:
        sys_nodes = _generate_systematic_candidates(
            available_fields,
            windows=config.windows,
            max_depth=config.max_depth,
            max_candidates=config.systematic_max_candidates,
        )
        sys_proposals: list[_CandidateProposal] = []
        for node in sys_nodes:
            expr_str = format_factor(node)
            if expr_str in evaluated_by_expr:
                continue
            sys_proposals.append(
                _CandidateProposal(
                    spec=FactorSpec(
                        name=canonical_discovered_factor_name(node),
                        expr=node,
                        category="discovered_systematic",
                        description=f"Systematically enumerated causal Factor: {expr_str}",
                    ),
                    source="systematic",
                    generation=0,
                )
            )
        _register_and_evaluate(sys_proposals)

    # 3. Deterministic seeded Genetic Programming over causal ASTs (Generations 1..G)
    def _build_initial_population() -> list[_EvaluatedCandidate]:
        initial_nodes: list[FactorNode] = []
        attempts = 0
        target_random = config.population_size
        while len(initial_nodes) < target_random and attempts < target_random * 8:
            attempts += 1
            depth = rng.randint(1, config.max_depth)
            try:
                node = _random_tree(
                    rng,
                    available_fields,
                    config.windows,
                    target_depth=depth,
                    allow_cs=True,
                )
            except (FactorDepthError, FactorValidationError):
                continue
            if _is_non_degenerate_ast(node, max_depth=config.max_depth):
                initial_nodes.append(node)

        _register_and_evaluate(_wrap_evolutionary_proposals(initial_nodes, generation=1))
        ranked = sorted(evaluated_by_expr.values(), key=_candidate_rank_key, reverse=True)
        return ranked[: config.population_size]

    population = _build_initial_population()

    def _tournament_pick(pool: Sequence[_EvaluatedCandidate]) -> _EvaluatedCandidate:
        k = min(config.tournament_size, len(pool))
        contenders = rng.sample(list(pool), k)
        return max(contenders, key=_candidate_rank_key)

    elite_count = max(1, math.ceil(config.elite_fraction * config.population_size))
    for gen in range(2, config.generations + 1):
        if not population:
            break
        ranked_pop = sorted(population, key=_candidate_rank_key, reverse=True)
        elites = ranked_pop[:elite_count]
        offspring_nodes: list[FactorNode] = []
        target_offspring = max(1, config.population_size - len(elites))
        attempts = 0
        while len(offspring_nodes) < target_offspring and attempts < target_offspring * 8:
            attempts += 1
            draw = rng.random()
            child_node: FactorNode | None = None
            if draw < config.crossover_rate and len(ranked_pop) >= 2:
                pa = _tournament_pick(ranked_pop)
                pb = _tournament_pick(ranked_pop)
                child_node = _crossover_trees(
                    rng, pa.spec.expr, pb.spec.expr, max_depth=config.max_depth
                )
            elif draw < config.crossover_rate + config.mutation_rate:
                parent = _tournament_pick(ranked_pop)
                child_node = _mutate_tree(
                    rng,
                    parent.spec.expr,
                    available_fields,
                    config.windows,
                    max_depth=config.max_depth,
                )
            else:
                depth = rng.randint(1, config.max_depth)
                try:
                    cand = _random_tree(
                        rng, available_fields, config.windows, target_depth=depth, allow_cs=True
                    )
                    if _is_non_degenerate_ast(cand, max_depth=config.max_depth):
                        child_node = cand
                except (FactorDepthError, FactorValidationError):
                    child_node = None

            if child_node is not None:
                offspring_nodes.append(child_node)

        newly_evaluated = _register_and_evaluate(
            _wrap_evolutionary_proposals(offspring_nodes, generation=gen)
        )
        next_pool_map: dict[str, _EvaluatedCandidate] = {
            item.record.expression: item for item in elites
        }
        for item in newly_evaluated:
            next_pool_map[item.record.expression] = item
        population = sorted(next_pool_map.values(), key=_candidate_rank_key, reverse=True)[
            : config.population_size
        ]

    # 4. Multi-stage admission & greedy Spearman orthogonalization
    all_evaluated = sorted(evaluated_by_expr.values(), key=_candidate_rank_key, reverse=True)
    strict_passers = [item for item in all_evaluated if item.record.rejection_reason is None]
    strict_failed = [item for item in all_evaluated if item.record.rejection_reason is not None]

    admitted_items: list[_EvaluatedCandidate] = []
    final_records_by_expr: dict[str, CandidateFactorRecord] = {}
    max_admitted_corr = 0.0
    prefix_mutated_pair = (
        _build_prefix_mutated_panel(train_panel) if config.verify_prefix_invariance else None
    )

    def _try_admit(
        item: _EvaluatedCandidate,
        *,
        is_backfill: bool,
        cap: int,
    ) -> bool:
        nonlocal max_admitted_corr
        rec = item.record
        if len(admitted_items) >= cap:
            if not is_backfill:
                final_records_by_expr[rec.expression] = replace(
                    rec,
                    admitted=False,
                    rejection_reason="pool_cap_reached",
                )
            return False

        best_abs_rho = 0.0
        best_corr_name: str | None = None
        for existing in admitted_items:
            rho = compute_pairwise_spearman(
                item.sampled_values,
                existing.sampled_values,
                sampled_mask,
            )
            abs_rho = abs(rho)
            if abs_rho > best_abs_rho or best_corr_name is None:
                best_abs_rho = abs_rho
                best_corr_name = existing.spec.name

        if admitted_items and best_abs_rho >= config.admission.max_pairwise_spearman:
            if not is_backfill:
                final_records_by_expr[rec.expression] = replace(
                    rec,
                    max_corr_with_admitted=best_abs_rho,
                    most_correlated_factor=best_corr_name,
                    admitted=False,
                    rejection_reason="high_spearman_correlation",
                )
            return False

        cpu_full: npt.NDArray[np.float64] | None = None
        parity_ok: bool | None = None
        if resolved_backend == "cuda":
            cpu_full = evaluate_factor_cpu(item.spec.expr, train_panel)
            parity_ok = bool(
                np.allclose(
                    item.sampled_values,
                    cpu_full[row_indices],
                    atol=CUDA_PARITY_ATOL,
                    rtol=0.0,
                    equal_nan=True,
                )
            )
            if not parity_ok:
                final_records_by_expr[rec.expression] = replace(
                    rec,
                    cuda_cpu_parity_ok=False,
                    admitted=False,
                    rejection_reason="cuda_cpu_parity_failed",
                )
                return False

        prefix_ok: bool | None = None
        if config.verify_prefix_invariance:
            prefix_ok = verify_factor_prefix_invariance(
                item.spec.expr,
                train_panel,
                baseline_output=cpu_full,
                mutated_pair=prefix_mutated_pair,
            )
            if not prefix_ok:
                final_records_by_expr[rec.expression] = replace(
                    rec,
                    prefix_invariant=False,
                    cuda_cpu_parity_ok=parity_ok,
                    admitted=False,
                    rejection_reason="prefix_invariance_failed",
                )
                return False

        if admitted_items and best_abs_rho > max_admitted_corr:
            max_admitted_corr = best_abs_rho

        admitted_items.append(item)
        final_records_by_expr[rec.expression] = replace(
            rec,
            prefix_invariant=prefix_ok,
            cuda_cpu_parity_ok=parity_ok,
            max_corr_with_admitted=best_abs_rho if len(admitted_items) > 1 else 0.0,
            most_correlated_factor=best_corr_name if len(admitted_items) > 1 else None,
            admitted=True,
            relaxed_backfill=is_backfill,
            rejection_reason=None,
        )
        return True

    for item in strict_passers:
        _try_admit(item, is_backfill=False, cap=config.admission.max_admitted_factors)

    # Record strict failures before optional minimum-pool backfill
    for item in strict_failed:
        final_records_by_expr[item.record.expression] = item.record

    if (
        config.admission.relax_gate_if_below_min
        and len(admitted_items) < config.admission.min_admitted_factors
    ):
        for item in strict_failed:
            if len(admitted_items) >= config.admission.min_admitted_factors:
                break
            # Controlled backfill still enforces hard observation count and turnover ceiling.
            if (
                item.record.n_ic_observations < config.admission.min_ic_observations
                or item.record.factor_turnover > config.admission.max_factor_turnover
            ):
                continue
            _try_admit(item, is_backfill=True, cap=config.admission.min_admitted_factors)

    # Final ordered candidate audit trail (admitted first, then by fitness DESC)
    final_records = tuple(
        sorted(
            final_records_by_expr.values(),
            key=lambda r: (
                not r.admitted,
                -r.fitness_score,
                -abs(r.icir),
                r.expression,
            ),
        )
    )

    rejection_counts: dict[str, int] = {}
    for rec in final_records:
        if not rec.admitted and rec.rejection_reason is not None:
            rejection_counts[rec.rejection_reason] = (
                rejection_counts.get(rec.rejection_reason, 0) + 1
            )

    return FoldDiscoverySummary(
        fold_id=fold_id,
        seed=config.seed,
        backend_used=resolved_backend,
        total_candidates_evaluated=len(final_records),
        strict_gate_passed_count=len(strict_passers),
        admitted_factors=tuple(item.spec for item in admitted_items),
        candidates=final_records,
        rejection_counts=rejection_counts,
        max_admitted_pairwise_spearman=max_admitted_corr,
    )


def build_discovery_report_summary(
    *,
    config: FactorDiscoveryConfig,
    fold_discoveries: Sequence[FoldDiscoverySummary],
    factor_attribution_map: Mapping[str, tuple[float, float]] | None = None,
) -> DiscoveryReportSummary:
    """Aggregate per-fold discovery trial histories and promoted Factors for reporting & DSR."""
    if not fold_discoveries:
        raise ValueError("fold_discoveries must be non-empty")

    total_trials = sum(fold.total_candidates_evaluated for fold in fold_discoveries)
    unique_exprs: set[str] = set()
    admitted_records_by_name: dict[str, list[CandidateFactorRecord]] = {}

    for fold in fold_discoveries:
        for rec in fold.candidates:
            unique_exprs.add(rec.expression)
            if rec.admitted:
                admitted_records_by_name.setdefault(rec.name, []).append(rec)

    attr_map = factor_attribution_map or {}
    promoted_rows: list[PromotedFactorDigest] = []
    for name, records in admitted_records_by_name.items():
        first = records[0]
        gross_ret, net_ret = attr_map.get(name, (0.0, 0.0))
        promoted_rows.append(
            PromotedFactorDigest(
                name=name,
                expression=first.expression,
                source=first.source,
                depth=first.depth,
                folds_promoted=len(records),
                backfill_folds=sum(1 for r in records if r.relaxed_backfill),
                mean_train_ic=float(np.mean([r.mean_rank_ic for r in records])),
                mean_train_icir=float(np.mean([r.icir for r in records])),
                mean_subperiod_consistency=float(
                    np.mean([r.subperiod_sign_consistency for r in records])
                ),
                mean_factor_turnover=float(np.mean([r.factor_turnover for r in records])),
                gross_marginal_return=float(gross_ret),
                net_marginal_return_est=float(net_ret),
            )
        )

    promoted_rows.sort(
        key=lambda row: (
            -row.folds_promoted,
            -abs(row.gross_marginal_return),
            -abs(row.mean_train_icir),
            row.name,
        )
    )
    unique_count = len(unique_exprs)
    effective_trials = max(1, unique_count)

    return DiscoveryReportSummary(
        backend_used=fold_discoveries[0].backend_used,
        seed=config.seed,
        max_depth=config.max_depth,
        max_pairwise_spearman=config.admission.max_pairwise_spearman,
        total_trials_evaluated=total_trials,
        unique_candidate_expressions=unique_count,
        effective_trials_for_dsr=effective_trials,
        fold_summaries=tuple(fold_discoveries),
        promoted_factors=tuple(promoted_rows),
    )
