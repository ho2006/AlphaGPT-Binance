"""Offline research workflows, Purged Walk-Forward, Baseline Suite, and Sealed Holdout guard."""

from __future__ import annotations

import importlib.util

from alphagpt_binance.research.baselines import (
    BASELINE_LABELS,
    BASELINE_NAMES,
    BaselineResult,
    run_baseline_suite,
)
from alphagpt_binance.research.combiners import (
    COMBINER_METHODS,
    CombinerConfig,
    CombinerMethod,
    FoldFactorFit,
    ForwardLabelResult,
    compute_forward_net_labels,
    compute_signal_turnover,
    cross_sectional_zscore_matrix,
    fit_factor_combiner,
    rasterize_bar_funding,
)
from alphagpt_binance.research.diagnostics import (
    DsrDiagnostics,
    FactorMarginalAttributionRow,
    RegimeBreakdownRow,
    YearlyBreakdownRow,
    compute_bull_bear_regime_breakdown,
    compute_deflated_sharpe_ratio,
    compute_factor_marginal_attribution,
    compute_yearly_breakdown,
    extract_daily_returns,
)
from alphagpt_binance.research.discovery import (
    CUDA_PARITY_ATOL,
    CandidateFactorRecord,
    CandidateSource,
    DiscoveryBackend,
    DiscoveryReportSummary,
    FactorAdmissionConfig,
    FactorDiscoveryConfig,
    FoldDiscoverySummary,
    PromotedFactorDigest,
    RejectionReason,
    ResolvedBackend,
    build_discovery_report_summary,
    canonical_discovered_factor_name,
    compute_pairwise_spearman,
    derive_fold_discovery_seed,
    discover_factors_on_train_window,
    evaluate_single_factor_gate,
    resolve_discovery_backend,
    slice_factor_panel,
    verify_factor_prefix_invariance,
)
from alphagpt_binance.research.holdout import (
    HoldoutBounds,
    HoldoutGuardedStore,
    HoldoutMode,
    ProtocolFingerprint,
    ResearchError,
    SealedHoldoutGuard,
    SealedHoldoutPolicy,
    SealedHoldoutViolationError,
)
from alphagpt_binance.research.runner import (
    BASELINE_EQUITY_SCHEMA,
    RESEARCH_EQUITY_CURVE_SCHEMA,
    WALK_FORWARD_FOLDS_SCHEMA,
    CadenceComparisonEntry,
    CostStressEntry,
    ResearchResult,
    run_research,
)
from alphagpt_binance.research.walk_forward import (
    BarMatrices,
    LoadedMarketContext,
    ResearchConfig,
    WalkForwardConfig,
    WalkForwardFoldResult,
    WalkForwardFoldSpec,
    WalkForwardReplayOutput,
    WindowMode,
    build_purged_walk_forward_folds,
    build_sealed_holdout_fold,
    discover_and_fit_walk_forward_folds,
    extract_bar_market_states,
    fit_walk_forward_folds,
    load_research_market_context,
    prepare_walk_forward_folds,
    replay_walk_forward_oos,
    resolve_discovery_extra_fields,
    run_purged_walk_forward,
)

_RESEARCH_MODULES: tuple[str, ...] = ("torch", "scipy", "sklearn")

__all__ = [
    "BASELINE_EQUITY_SCHEMA",
    "BASELINE_LABELS",
    "BASELINE_NAMES",
    "COMBINER_METHODS",
    "CUDA_PARITY_ATOL",
    "RESEARCH_EQUITY_CURVE_SCHEMA",
    "WALK_FORWARD_FOLDS_SCHEMA",
    "BarMatrices",
    "BaselineResult",
    "CadenceComparisonEntry",
    "CandidateFactorRecord",
    "CandidateSource",
    "CombinerConfig",
    "CombinerMethod",
    "CostStressEntry",
    "DiscoveryBackend",
    "DiscoveryReportSummary",
    "DsrDiagnostics",
    "FactorAdmissionConfig",
    "FactorDiscoveryConfig",
    "FactorMarginalAttributionRow",
    "FoldDiscoverySummary",
    "FoldFactorFit",
    "ForwardLabelResult",
    "HoldoutBounds",
    "HoldoutGuardedStore",
    "HoldoutMode",
    "LoadedMarketContext",
    "PromotedFactorDigest",
    "ProtocolFingerprint",
    "RegimeBreakdownRow",
    "RejectionReason",
    "ResearchConfig",
    "ResearchError",
    "ResearchResult",
    "ResolvedBackend",
    "SealedHoldoutGuard",
    "SealedHoldoutPolicy",
    "SealedHoldoutViolationError",
    "WalkForwardConfig",
    "WalkForwardFoldResult",
    "WalkForwardFoldSpec",
    "WalkForwardReplayOutput",
    "WindowMode",
    "YearlyBreakdownRow",
    "build_discovery_report_summary",
    "build_purged_walk_forward_folds",
    "build_sealed_holdout_fold",
    "canonical_discovered_factor_name",
    "compute_bull_bear_regime_breakdown",
    "compute_deflated_sharpe_ratio",
    "compute_factor_marginal_attribution",
    "compute_forward_net_labels",
    "compute_pairwise_spearman",
    "compute_signal_turnover",
    "compute_yearly_breakdown",
    "cross_sectional_zscore_matrix",
    "derive_fold_discovery_seed",
    "discover_and_fit_walk_forward_folds",
    "discover_factors_on_train_window",
    "evaluate_single_factor_gate",
    "extract_bar_market_states",
    "extract_daily_returns",
    "fit_factor_combiner",
    "fit_walk_forward_folds",
    "load_research_market_context",
    "missing_research_dependencies",
    "prepare_walk_forward_folds",
    "rasterize_bar_funding",
    "replay_walk_forward_oos",
    "require_research_dependencies",
    "research_dependencies_available",
    "resolve_discovery_backend",
    "resolve_discovery_extra_fields",
    "run_baseline_suite",
    "run_purged_walk_forward",
    "run_research",
    "slice_factor_panel",
    "verify_factor_prefix_invariance",
]


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ValueError:
        return False


def missing_research_dependencies() -> tuple[str, ...]:
    """Return optional [research] top-level module names that are not installed."""
    return tuple(name for name in _RESEARCH_MODULES if not _module_available(name))


def research_dependencies_available() -> bool:
    """Return True only when all optional [research] dependencies are installed."""
    return len(missing_research_dependencies()) == 0


def require_research_dependencies() -> None:
    """Ensure optional CUDA/PyTorch research dependencies are installed before running research."""
    missing = missing_research_dependencies()
    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"Optional [research] dependencies are missing ({missing_list}). "
            "On Windows with NVIDIA CUDA, install the matching CUDA PyTorch wheel from "
            "https://download.pytorch.org/whl/cu128 (or cu130) first, then run: "
            "pip install -e '.[research]'"
        )
