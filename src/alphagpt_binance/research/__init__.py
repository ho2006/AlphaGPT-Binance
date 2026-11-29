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
    extract_bar_market_states,
    fit_walk_forward_folds,
    load_research_market_context,
    replay_walk_forward_oos,
    run_purged_walk_forward,
)

_RESEARCH_MODULES: tuple[str, ...] = ("torch", "scipy", "sklearn")

__all__ = [
    "BASELINE_EQUITY_SCHEMA",
    "BASELINE_LABELS",
    "BASELINE_NAMES",
    "COMBINER_METHODS",
    "RESEARCH_EQUITY_CURVE_SCHEMA",
    "WALK_FORWARD_FOLDS_SCHEMA",
    "BarMatrices",
    "BaselineResult",
    "CadenceComparisonEntry",
    "CombinerConfig",
    "CombinerMethod",
    "CostStressEntry",
    "DsrDiagnostics",
    "FactorMarginalAttributionRow",
    "FoldFactorFit",
    "ForwardLabelResult",
    "HoldoutBounds",
    "HoldoutGuardedStore",
    "HoldoutMode",
    "LoadedMarketContext",
    "ProtocolFingerprint",
    "RegimeBreakdownRow",
    "ResearchConfig",
    "ResearchError",
    "ResearchResult",
    "SealedHoldoutGuard",
    "SealedHoldoutPolicy",
    "SealedHoldoutViolationError",
    "WalkForwardConfig",
    "WalkForwardFoldResult",
    "WalkForwardFoldSpec",
    "WalkForwardReplayOutput",
    "WindowMode",
    "YearlyBreakdownRow",
    "build_purged_walk_forward_folds",
    "build_sealed_holdout_fold",
    "compute_bull_bear_regime_breakdown",
    "compute_deflated_sharpe_ratio",
    "compute_factor_marginal_attribution",
    "compute_forward_net_labels",
    "compute_yearly_breakdown",
    "extract_bar_market_states",
    "extract_daily_returns",
    "fit_factor_combiner",
    "fit_walk_forward_folds",
    "load_research_market_context",
    "missing_research_dependencies",
    "rasterize_bar_funding",
    "replay_walk_forward_oos",
    "require_research_dependencies",
    "research_dependencies_available",
    "run_baseline_suite",
    "run_purged_walk_forward",
    "run_research",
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
