"""Purged Walk-Forward fold scheduling and continuous-compounding OOS replay engine."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from alphagpt_binance.data.models import HOUR_MS, ContractSpec, DataError, MarginBracket
from alphagpt_binance.data.store import ParquetMarketStore
from alphagpt_binance.data.universe import UniverseConfig, UniverseResult, build_dynamic_universe
from alphagpt_binance.execution.backtest_broker import BacktestBroker, BacktestBrokerConfig
from alphagpt_binance.execution.backtest_runner import (
    ATTRIBUTION_SCHEMA,
    BacktestResult,
    _append_attribution_rows,
    _build_macro_reference_series,
    _collect_ast_fields,
    _compute_backtest_metrics,
    _load_brackets_from_store,
    _load_funding_schedule,
    _load_specs_from_store,
)
from alphagpt_binance.execution.broker import (
    BarMarketState,
    CostModelConfig,
    FundingSettlementInput,
)
from alphagpt_binance.factors import (
    CANONICAL_FIELDS,
    FactorPanel,
    FactorSpec,
    evaluate_factor_catalog,
    format_factor,
    get_seed_factors,
    load_factor_panel,
)
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorPortfolioEngine,
    FactorWeight,
    RiskEnvelopeConfig,
    compute_causal_macro_offset,
    compute_lagged_annual_volatility,
)
from alphagpt_binance.research.combiners import (
    CombinerConfig,
    FoldFactorFit,
    compute_forward_net_labels,
    fit_factor_combiner,
)
from alphagpt_binance.research.discovery import (
    FactorDiscoveryConfig,
    FoldDiscoverySummary,
    derive_fold_discovery_seed,
    discover_factors_on_train_window,
    slice_factor_panel,
)
from alphagpt_binance.research.holdout import (
    HoldoutBounds,
    ResearchError,
    SealedHoldoutGuard,
    SealedHoldoutPolicy,
    add_utc_months,
    format_utc_ms,
)
from alphagpt_binance.runtime.clock import Clock, ensure_utc, to_utc_ms

WindowMode = Literal["expanding", "rolling"]

_REQUIRED_EXECUTION_FIELDS: tuple[str, ...] = (
    "close",
    "high",
    "low",
    "quote_volume",
    "mark_close",
    "mark_high",
    "mark_low",
)


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Quarterly Purged Walk-Forward window and Purge/Embargo isolation settings."""

    train_window_months: int = 24
    test_window_months: int = 3
    window_mode: WindowMode = "expanding"
    purge_hours: int = 24
    embargo_hours: int = 48

    def __post_init__(self) -> None:
        if self.train_window_months < 1:
            raise ValueError(f"train_window_months must be >= 1, got {self.train_window_months}")
        if self.test_window_months < 1:
            raise ValueError(f"test_window_months must be >= 1, got {self.test_window_months}")
        if self.window_mode not in ("expanding", "rolling"):
            raise ValueError(f"Unsupported window_mode {self.window_mode!r}")
        if self.purge_hours < 1:
            raise ValueError(f"purge_hours must be >= 1, got {self.purge_hours}")
        if not (24 <= self.embargo_hours <= 72):
            raise ValueError(
                f"embargo_hours must lie in [24, 72] hours for Purged Walk-Forward isolation, "
                f"got {self.embargo_hours}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_window_months": self.train_window_months,
            "test_window_months": self.test_window_months,
            "window_mode": self.window_mode,
            "purge_hours": self.purge_hours,
            "embargo_hours": self.embargo_hours,
        }


@dataclass(frozen=True, slots=True)
class ResearchConfig:
    """End-to-end offline research, Purged Walk-Forward, and validation configuration."""

    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    combiner: CombinerConfig = field(default_factory=CombinerConfig)
    holdout: SealedHoldoutPolicy = field(default_factory=SealedHoldoutPolicy)
    risk_envelope: RiskEnvelopeConfig = field(default_factory=RiskEnvelopeConfig)
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    universe_config: UniverseConfig = field(default_factory=UniverseConfig)
    initial_equity: float = 10_000.0
    rebalance_cadence_hours: int = 4
    use_dynamic_universe: bool = True
    cost_stress_multipliers: tuple[float, ...] = (1.5, 2.0)
    cadence_comparison_hours: tuple[int, ...] = (1, 4, 8)
    trial_count: int | None = None
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    discovery: FactorDiscoveryConfig | None = None

    def __post_init__(self) -> None:
        if self.walk_forward.purge_hours < self.combiner.label_horizon_hours:
            raise ValueError(
                f"walk_forward.purge_hours ({self.walk_forward.purge_hours}) must be >= "
                f"combiner.label_horizon_hours ({self.combiner.label_horizon_hours}) "
                "to prevent cross-boundary label leakage."
            )
        if not math.isfinite(self.initial_equity) or self.initial_equity <= 0.0:
            raise ValueError(f"initial_equity must be finite and > 0, got {self.initial_equity!r}")
        if self.rebalance_cadence_hours < 1 or 24 % self.rebalance_cadence_hours != 0:
            raise ValueError(
                "rebalance_cadence_hours must divide 24 evenly (e.g. 1, 4, 8), "
                f"got {self.rebalance_cadence_hours}"
            )
        for mult in self.cost_stress_multipliers:
            if not math.isfinite(mult) or mult <= 0.0:
                raise ValueError(f"cost_stress_multipliers must be > 0, got {mult!r}")
        for cadence in self.cadence_comparison_hours:
            if cadence < 1 or 24 % cadence != 0:
                raise ValueError(f"Invalid cadence_comparison_hours entry: {cadence!r}")
        if self.trial_count is not None and self.trial_count < 1:
            raise ValueError(f"trial_count must be >= 1 or None, got {self.trial_count}")
        if self.start_utc is not None:
            object.__setattr__(self, "start_utc", ensure_utc(self.start_utc))
        if self.end_utc is not None:
            object.__setattr__(self, "end_utc", ensure_utc(self.end_utc))
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.start_utc > self.end_utc
        ):
            raise ValueError("start_utc must not exceed end_utc")

    def to_dict(self) -> dict[str, Any]:
        return {
            "walk_forward": self.walk_forward.to_dict(),
            "combiner": self.combiner.to_dict(),
            "holdout": self.holdout.to_dict(),
            "risk_envelope": self.risk_envelope.to_dict(),
            "cost_model": {
                "taker_fee_rate": self.cost_model.taker_fee_rate,
                "base_slippage_bps": self.cost_model.base_slippage_bps,
                "volatility_slippage_coeff": self.cost_model.volatility_slippage_coeff,
                "liquidity_slippage_coeff": self.cost_model.liquidity_slippage_coeff,
                "max_slippage_frac": self.cost_model.max_slippage_frac,
                "fallback_slippage_bps": self.cost_model.fallback_slippage_bps,
                "min_quote_volume_usdt": self.cost_model.min_quote_volume_usdt,
                "cost_multiplier": self.cost_model.cost_multiplier,
            },
            "universe_config": {
                "frequency": self.universe_config.frequency,
                "enter_rank": self.universe_config.enter_rank,
                "exit_rank": self.universe_config.exit_rank,
                "min_listing_days": self.universe_config.min_listing_days,
                "volume_lookback_days": self.universe_config.volume_lookback_days,
                "delisting_lead_hours": self.universe_config.delisting_lead_hours,
            },
            "initial_equity": self.initial_equity,
            "rebalance_cadence_hours": self.rebalance_cadence_hours,
            "use_dynamic_universe": self.use_dynamic_universe,
            "cost_stress_multipliers": list(self.cost_stress_multipliers),
            "cadence_comparison_hours": list(self.cadence_comparison_hours),
            "trial_count": self.trial_count,
            "start_utc": self.start_utc.isoformat() if self.start_utc is not None else None,
            "end_utc": self.end_utc.isoformat() if self.end_utc is not None else None,
            "discovery": self.discovery.to_dict() if self.discovery is not None else None,
        }


@dataclass(frozen=True, slots=True)
class WalkForwardFoldSpec:
    """Exact index and timestamp bounds of one Purged Walk-Forward fold."""

    fold_id: int
    train_start_idx: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int
    train_start_ms: int
    train_end_ms: int
    max_train_label_end_ms: int
    purge_hours: int
    embargo_hours: int
    test_start_ms: int
    test_end_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_start_ms": self.train_start_ms,
            "train_start_utc": format_utc_ms(self.train_start_ms),
            "train_end_ms": self.train_end_ms,
            "train_end_utc": format_utc_ms(self.train_end_ms),
            "max_train_label_end_ms": self.max_train_label_end_ms,
            "max_train_label_end_utc": format_utc_ms(self.max_train_label_end_ms),
            "purge_hours": self.purge_hours,
            "embargo_hours": self.embargo_hours,
            "test_start_ms": self.test_start_ms,
            "test_start_utc": format_utc_ms(self.test_start_ms),
            "test_end_ms": self.test_end_ms,
            "test_end_utc": format_utc_ms(self.test_end_ms),
        }


@dataclass(frozen=True, slots=True)
class WalkForwardFoldResult:
    """Per-fold OOS performance, transition costs, and train-only fitted Factor weights."""

    spec: WalkForwardFoldSpec
    fit: FoldFactorFit
    equity_start: float
    equity_end: float
    oos_return: float
    oos_max_drawdown: float
    oos_bars: int
    rebalance_count: int
    transition_turnover: float
    transition_fees: float
    transition_slippage: float
    admitted_factors: tuple[FactorSpec, ...] = ()
    discovery: FoldDiscoverySummary | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **self.spec.to_dict(),
            "equity_start": self.equity_start,
            "equity_end": self.equity_end,
            "oos_return": self.oos_return,
            "oos_max_drawdown": self.oos_max_drawdown,
            "oos_bars": self.oos_bars,
            "rebalance_count": self.rebalance_count,
            "transition_turnover": self.transition_turnover,
            "transition_fees": self.transition_fees,
            "transition_slippage": self.transition_slippage,
            "fit": self.fit.to_dict(),
        }
        if self.admitted_factors:
            payload["admitted_factors"] = [
                {
                    "name": spec.name,
                    "category": spec.category,
                    "expression": format_factor(spec.expr),
                    "depth": spec.expr.depth,
                }
                for spec in self.admitted_factors
            ]
        if self.discovery is not None:
            payload["discovery"] = self.discovery.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class WalkForwardReplayOutput:
    """Continuous compounded OOS BacktestResult plus per-fold diagnostics and locked portfolio."""

    folds: tuple[WalkForwardFoldResult, ...]
    backtest: BacktestResult
    locked_portfolio: FactorPortfolioConfig
    holdout_bounds: HoldoutBounds
    panel_bars_ms: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LoadedMarketContext:
    """Preloaded panel, Factor outputs, specs, brackets, and Funding Settlement schedule."""

    panel: FactorPanel
    factor_specs: tuple[FactorSpec, ...]
    factor_outputs: Mapping[str, npt.NDArray[np.float64]]
    specs: Mapping[str, ContractSpec]
    brackets: Mapping[str, tuple[MarginBracket, ...]]
    funding_schedule: Mapping[int, list[FundingSettlementInput]]
    force_flatten_matrix: npt.NDArray[np.bool_]
    universe: UniverseResult | None


@dataclass(frozen=True, slots=True)
class BarMatrices:
    """Bundled OHLCV and mark-price matrices for bar-by-bar Broker replay."""

    symbols: tuple[str, ...]
    close: npt.NDArray[np.float64]
    high: npt.NDArray[np.float64]
    low: npt.NDArray[np.float64]
    quote_volume: npt.NDArray[np.float64]
    mark_close: npt.NDArray[np.float64]
    mark_high: npt.NDArray[np.float64]
    mark_low: npt.NDArray[np.float64]

    @classmethod
    def from_panel(cls, panel: FactorPanel) -> BarMatrices:
        return cls(
            symbols=panel.symbols,
            close=panel.get_field("close"),
            high=panel.get_field("high"),
            low=panel.get_field("low"),
            quote_volume=panel.get_field("quote_volume"),
            mark_close=panel.get_field("mark_close"),
            mark_high=panel.get_field("mark_high"),
            mark_low=panel.get_field("mark_low"),
        )


def _build_fold_spec(
    decision_bars_ms: npt.NDArray[np.int64],
    *,
    fold_id: int,
    test_start_idx: int,
    test_end_idx: int,
    window_anchor_dt: datetime,
    wf_config: WalkForwardConfig,
    label_horizon_hours: int,
) -> WalkForwardFoldSpec | None:
    """Resolve purged+embargoed train indices for a test slice `[test_start_idx, test_end_idx]`."""
    first_bar_ms = int(decision_bars_ms[0])
    actual_test_start_ms = int(decision_bars_ms[test_start_idx])
    actual_test_end_ms = int(decision_bars_ms[test_end_idx])

    horizon_ms = int(label_horizon_hours) * HOUR_MS
    total_gap_ms = (wf_config.purge_hours + wf_config.embargo_hours) * HOUR_MS
    embargo_ms = wf_config.embargo_hours * HOUR_MS
    max_train_bar_ms = min(
        actual_test_start_ms - total_gap_ms,
        actual_test_start_ms - embargo_ms - horizon_ms,
    )
    if wf_config.window_mode == "rolling":
        train_start_dt = add_utc_months(window_anchor_dt, -wf_config.train_window_months)
        train_start_bound_ms = max(first_bar_ms, to_utc_ms(train_start_dt))
    else:
        train_start_bound_ms = first_bar_ms

    train_start_idx = int(np.searchsorted(decision_bars_ms, train_start_bound_ms, side="left"))
    train_end_idx = int(np.searchsorted(decision_bars_ms, max_train_bar_ms, side="right")) - 1
    if train_end_idx < train_start_idx or train_end_idx >= test_start_idx:
        return None

    actual_train_end_ms = int(decision_bars_ms[train_end_idx])
    return WalkForwardFoldSpec(
        fold_id=fold_id,
        train_start_idx=train_start_idx,
        train_end_idx=train_end_idx,
        test_start_idx=test_start_idx,
        test_end_idx=test_end_idx,
        train_start_ms=int(decision_bars_ms[train_start_idx]),
        train_end_ms=actual_train_end_ms,
        max_train_label_end_ms=actual_train_end_ms + horizon_ms,
        purge_hours=wf_config.purge_hours,
        embargo_hours=wf_config.embargo_hours,
        test_start_ms=actual_test_start_ms,
        test_end_ms=actual_test_end_ms,
    )


def build_purged_walk_forward_folds(
    decision_bars_ms: npt.NDArray[np.int64],
    wf_config: WalkForwardConfig,
    *,
    label_horizon_hours: int,
) -> tuple[WalkForwardFoldSpec, ...]:
    """Construct contiguous quarterly Purged Walk-Forward folds with strict Purge + Embargo."""
    if wf_config.purge_hours < label_horizon_hours:
        raise ValueError(
            f"purge_hours ({wf_config.purge_hours}) must be >= label_horizon_hours "
            f"({label_horizon_hours})"
        )
    if decision_bars_ms.size == 0:
        raise ResearchError("Cannot build Purged Walk-Forward folds on an empty bar sequence")

    first_bar_ms = int(decision_bars_ms[0])
    last_bar_ms = int(decision_bars_ms[-1])
    first_dt = datetime.fromtimestamp(first_bar_ms / 1000, tz=UTC)

    folds: list[WalkForwardFoldSpec] = []
    cur_test_dt = add_utc_months(first_dt, wf_config.train_window_months)
    fold_id = 0

    while True:
        test_start_bound_ms = to_utc_ms(cur_test_dt)
        if test_start_bound_ms > last_bar_ms:
            break
        test_start_idx = int(np.searchsorted(decision_bars_ms, test_start_bound_ms, side="left"))
        if test_start_idx >= decision_bars_ms.size:
            break

        next_test_dt = add_utc_months(cur_test_dt, wf_config.test_window_months)
        next_bound_ms = to_utc_ms(next_test_dt)
        test_end_excl = int(np.searchsorted(decision_bars_ms, next_bound_ms, side="left"))
        test_end_idx = min(test_end_excl - 1, int(decision_bars_ms.size) - 1)
        if test_end_idx < test_start_idx:
            cur_test_dt = next_test_dt
            continue

        spec = _build_fold_spec(
            decision_bars_ms,
            fold_id=fold_id,
            test_start_idx=test_start_idx,
            test_end_idx=test_end_idx,
            window_anchor_dt=cur_test_dt,
            wf_config=wf_config,
            label_horizon_hours=label_horizon_hours,
        )
        if spec is not None:
            folds.append(spec)
            fold_id += 1

        if test_end_idx >= decision_bars_ms.size - 1:
            break
        cur_test_dt = next_test_dt

    if not folds:
        raise ResearchError(
            f"Insufficient history [{format_utc_ms(first_bar_ms)} .. {format_utc_ms(last_bar_ms)}] "
            f"to form any Purged Walk-Forward fold with train_window_months="
            f"{wf_config.train_window_months}, purge_hours={wf_config.purge_hours}, "
            f"embargo_hours={wf_config.embargo_hours}."
        )
    return tuple(folds)


def build_sealed_holdout_fold(
    decision_bars_ms: npt.NDArray[np.int64],
    *,
    holdout_start_ms: int,
    wf_config: WalkForwardConfig,
    label_horizon_hours: int,
) -> WalkForwardFoldSpec:
    """Build the single one-shot Sealed Holdout fold strictly separated by Purge + Embargo."""
    test_start_idx = int(np.searchsorted(decision_bars_ms, holdout_start_ms, side="left"))
    if test_start_idx >= decision_bars_ms.size:
        raise ResearchError("No Decision Bars found inside the Sealed Holdout window")
    test_end_idx = int(decision_bars_ms.size) - 1
    actual_test_start_ms = int(decision_bars_ms[test_start_idx])
    anchor_dt = datetime.fromtimestamp(actual_test_start_ms / 1000, tz=UTC)
    spec = _build_fold_spec(
        decision_bars_ms,
        fold_id=0,
        test_start_idx=test_start_idx,
        test_end_idx=test_end_idx,
        window_anchor_dt=anchor_dt,
        wf_config=wf_config,
        label_horizon_hours=label_horizon_hours,
    )
    if spec is None:
        raise ResearchError("Insufficient pre-holdout training history before Sealed Holdout")
    return spec


def load_research_market_context(
    store: ParquetMarketStore,
    *,
    factor_specs: Sequence[FactorSpec],
    extra_factor_specs: Sequence[FactorSpec] = (),
    extra_fields: Sequence[str] = (),
    universe_config: UniverseConfig,
    use_dynamic_universe: bool,
    start_utc: datetime | None,
    end_utc: datetime | None,
) -> LoadedMarketContext:
    """Load causal FactorPanel, evaluated Factors, ContractSpecs, brackets, and funding."""
    all_specs_map: dict[str, FactorSpec] = {}
    for spec in (*factor_specs, *extra_factor_specs):
        all_specs_map.setdefault(spec.name, spec)
    all_specs = tuple(all_specs_map.values())

    needed_fields: set[str] = set(_REQUIRED_EXECUTION_FIELDS)
    needed_fields.update(extra_fields)
    for spec in all_specs:
        _collect_ast_fields(spec.expr, needed_fields)

    resolved_universe: UniverseResult | None = None
    if use_dynamic_universe:
        resolved_universe = build_dynamic_universe(
            store,
            universe_config,
            start_utc=start_utc,
            end_utc=end_utc,
        )

    start_ms = to_utc_ms(start_utc) if start_utc is not None else None
    end_ms = to_utc_ms(end_utc) if end_utc is not None else None

    panel = load_factor_panel(
        store,
        universe=resolved_universe,
        fields=tuple(sorted(needed_fields)),
        start_decision_bar_ms=start_ms,
        end_decision_bar_ms=end_ms,
    )
    if panel.decision_bars_ms.size == 0:
        raise DataError("Loaded FactorPanel has zero Decision Bars")

    factor_outputs = evaluate_factor_catalog(all_specs, panel)
    specs = _load_specs_from_store(store, panel.symbols)
    brackets = _load_brackets_from_store(store, panel.symbols)
    funding_schedule = _load_funding_schedule(store, panel.symbols, panel.decision_bars_ms)

    if resolved_universe is not None:
        ff_df = resolved_universe.force_flatten_mask.reindex(
            index=panel.decision_bars_ms,
            columns=list(panel.symbols),
            fill_value=False,
        )
        force_flatten_matrix = ff_df.to_numpy(dtype=bool, copy=True)
    else:
        force_flatten_matrix = np.zeros(panel.shape, dtype=bool)

    return LoadedMarketContext(
        panel=panel,
        factor_specs=tuple(factor_specs),
        factor_outputs=factor_outputs,
        specs=specs,
        brackets=brackets,
        funding_schedule=funding_schedule,
        force_flatten_matrix=force_flatten_matrix,
        universe=resolved_universe,
    )


def build_portfolio_config_from_fit(
    *,
    name: str,
    factor_specs: Sequence[FactorSpec],
    fit: FoldFactorFit,
    risk_envelope: RiskEnvelopeConfig,
    rebalance_cadence_hours: int,
) -> FactorPortfolioConfig:
    """Convert a FoldFactorFit weight vector into a valid FactorPortfolioConfig."""
    active_weights: list[FactorWeight] = []
    for spec in factor_specs:
        w = float(fit.factor_weights.get(spec.name, 0.0))
        if math.isfinite(w) and abs(w) > 1e-12:
            active_weights.append(FactorWeight(factor=spec, weight=w))
    if not active_weights:
        eq = 1.0 / len(factor_specs)
        active_weights = [FactorWeight(factor=spec, weight=eq) for spec in factor_specs]
    return FactorPortfolioConfig(
        name=name,
        factors=tuple(active_weights),
        risk_envelope=risk_envelope,
        rebalance_cadence_hours=rebalance_cadence_hours,
        description=f"Combiner={fit.method} fitted on {fit.n_train_bars} bars",
    )


def extract_bar_market_states(
    bars: BarMatrices,
    *,
    t_idx: int,
    bar_ms: int,
) -> dict[str, BarMarketState]:
    """Build valid BarMarketState entries for all contracts at row `t_idx`."""
    market_states: dict[str, BarMarketState] = {}
    for col_idx, sym in enumerate(bars.symbols):
        c_val = float(bars.close[t_idx, col_idx])
        mc_val = float(bars.mark_close[t_idx, col_idx])
        if not (math.isfinite(c_val) and c_val > 0.0 and math.isfinite(mc_val) and mc_val > 0.0):
            continue
        h_val = float(bars.high[t_idx, col_idx])
        l_val = float(bars.low[t_idx, col_idx])
        mh_val = float(bars.mark_high[t_idx, col_idx])
        ml_val = float(bars.mark_low[t_idx, col_idx])
        qv_val = float(bars.quote_volume[t_idx, col_idx])
        market_states[sym] = BarMarketState(
            decision_bar_ms=bar_ms,
            open_time_ms=bar_ms - HOUR_MS,
            close=c_val,
            high=h_val if math.isfinite(h_val) and h_val >= c_val else c_val,
            low=l_val if math.isfinite(l_val) and 0.0 < l_val <= c_val else c_val,
            quote_volume=qv_val if math.isfinite(qv_val) and qv_val >= 0.0 else 0.0,
            mark_close=mc_val,
            mark_high=mh_val if math.isfinite(mh_val) and mh_val >= mc_val else mc_val,
            mark_low=ml_val if math.isfinite(ml_val) and 0.0 < ml_val <= mc_val else mc_val,
        )
    return market_states


def replay_walk_forward_oos(
    *,
    ctx: LoadedMarketContext,
    fold_specs: Sequence[WalkForwardFoldSpec],
    fold_fits: Sequence[FoldFactorFit],
    portfolio_name: str,
    risk_envelope: RiskEnvelopeConfig,
    cost_model: CostModelConfig,
    initial_equity: float,
    rebalance_cadence_hours: int,
    record_attribution: bool = True,
    fold_factor_specs: Sequence[Sequence[FactorSpec]] | None = None,
    fold_discoveries: Sequence[FoldDiscoverySummary] | None = None,
) -> tuple[BacktestResult, tuple[WalkForwardFoldResult, ...], FactorPortfolioConfig]:
    """Replay sequential OOS folds through ONE continuous BacktestBroker with switching costs."""
    if len(fold_specs) != len(fold_fits) or not fold_specs:
        raise ValueError("fold_specs and fold_fits must be non-empty and have identical lengths")
    if fold_factor_specs is not None and len(fold_factor_specs) != len(fold_specs):
        raise ValueError("fold_factor_specs length must match fold_specs length")
    if fold_discoveries is not None and len(fold_discoveries) != len(fold_specs):
        raise ValueError("fold_discoveries length must match fold_specs length")

    panel = ctx.panel
    bar_matrices = BarMatrices.from_panel(panel)

    macro_ref_series = _build_macro_reference_series(
        symbols=panel.symbols,
        close_matrix=bar_matrices.close,
        universe_mask=panel.universe_mask,
        reference_symbol=risk_envelope.macro_offset.reference_symbol,
    )

    broker = BacktestBroker(
        specs=ctx.specs,
        brackets=ctx.brackets,
        config=BacktestBrokerConfig(
            initial_equity=initial_equity,
            cost_model=cost_model,
        ),
    )

    equity_rows: list[dict[str, Any]] = []
    attribution_rows: list[dict[str, Any]] = []
    lagged_returns: list[float] = []
    prev_equity = initial_equity
    total_rebalance_count = 0
    last_vol_scale = 1.0
    last_dd_scale = 1.0
    latched_kill_switch = False

    fold_results: list[WalkForwardFoldResult] = []
    last_portfolio_cfg: FactorPortfolioConfig | None = None

    for fold_pos, (fold_spec, fit) in enumerate(zip(fold_specs, fold_fits, strict=True)):
        active_fold_specs = (
            tuple(fold_factor_specs[fold_pos])
            if fold_factor_specs is not None
            else ctx.factor_specs
        )
        active_fold_discovery = fold_discoveries[fold_pos] if fold_discoveries is not None else None
        fold_portfolio_cfg = build_portfolio_config_from_fit(
            name=f"{portfolio_name}_fold_{fold_spec.fold_id}",
            factor_specs=active_fold_specs,
            fit=fit,
            risk_envelope=risk_envelope,
            rebalance_cadence_hours=rebalance_cadence_hours,
        )
        last_portfolio_cfg = fold_portfolio_cfg
        engine = FactorPortfolioEngine(fold_portfolio_cfg)
        if latched_kill_switch:
            engine.latch_kill_switch()

        fold_equity_start = broker.get_account_snapshot().equity
        fold_peak_equity = fold_equity_start
        fold_max_dd = 0.0
        fold_rebalances = 0
        transition_turnover = 0.0
        transition_fees = 0.0
        transition_slippage = 0.0
        fold_bar_count = 0
        active_factor_names = fold_portfolio_cfg.factor_names

        for t_idx in range(fold_spec.test_start_idx, fold_spec.test_end_idx + 1):
            bar_ms = int(panel.decision_bars_ms[t_idx])
            bar_utc = format_utc_ms(bar_ms)
            is_fold_start = t_idx == fold_spec.test_start_idx
            fold_bar_count += 1

            market_states = extract_bar_market_states(
                bar_matrices,
                t_idx=t_idx,
                bar_ms=bar_ms,
            )
            broker.advance_bar(bar_ms, market_states)

            bar_funding_pnl = 0.0
            due_settlements = ctx.funding_schedule.get(t_idx)
            if due_settlements:
                settled = broker.settle_funding(bar_ms, due_settlements)
                bar_funding_pnl = sum(ev.cash_flow for ev in settled)

            snap_pre = broker.get_account_snapshot()
            if equity_rows:
                if prev_equity > 0.0 and not snap_pre.liquidated:
                    lagged_returns.append((snap_pre.equity / prev_equity) - 1.0)
                else:
                    lagged_returns.append(0.0)

            positions = broker.get_positions()
            force_syms = tuple(
                panel.symbols[col_idx]
                for col_idx in range(len(panel.symbols))
                if bool(ctx.force_flatten_matrix[t_idx, col_idx])
            )
            exited_held = any(
                (sym in force_syms)
                or (
                    sym in panel.symbols
                    and not bool(panel.universe_mask[t_idx, panel.symbols.index(sym)])
                )
                for sym in positions
            )
            urgent_dd_half = (
                snap_pre.drawdown >= risk_envelope.drawdown_half_threshold and last_dd_scale > 0.5
            )
            urgent_kill = (
                snap_pre.drawdown >= risk_envelope.drawdown_kill_threshold
                or engine.kill_switch_triggered
            )
            is_cadence_bar = ((bar_ms // HOUR_MS) % rebalance_cadence_hours) == 0

            bar_fees = 0.0
            bar_slippage = 0.0
            bar_turnover = 0.0
            bar_fill_count = 0
            rebalanced = False

            cur_exposures = {
                sym: (
                    (positions[sym].notional / snap_pre.equity)
                    if (sym in positions and snap_pre.equity > 0.0)
                    else 0.0
                )
                for sym in panel.symbols
            }
            bar_factor_slices: Mapping[str, npt.NDArray[np.float64]] = {
                fname: ctx.factor_outputs[fname][t_idx] for fname in active_factor_names
            }

            if not snap_pre.liquidated and (
                is_fold_start or is_cadence_bar or exited_held or urgent_dd_half or urgent_kill
            ):
                lagged_vol = compute_lagged_annual_volatility(
                    lagged_returns,
                    lookback_bars=risk_envelope.vol_lookback_bars,
                    min_observations=risk_envelope.vol_min_observations,
                    annualization_hours=risk_envelope.annualization_hours,
                )
                macro_sig = compute_causal_macro_offset(
                    macro_ref_series[: t_idx + 1],
                    risk_envelope.macro_offset,
                )
                decision = engine.decide_bar(
                    decision_bar_ms=bar_ms,
                    symbols=panel.symbols,
                    universe_mask=panel.universe_mask[t_idx],
                    factor_values=bar_factor_slices,
                    current_exposures=cur_exposures,
                    drawdown=snap_pre.drawdown,
                    force_flatten_symbols=force_syms,
                    lagged_annual_volatility=lagged_vol,
                    macro_offset_signal=macro_sig,
                )
                last_vol_scale = decision.vol_scale
                last_dd_scale = decision.drawdown_scale
                if decision.kill_switch_triggered:
                    latched_kill_switch = True

                exec_targets = {
                    sym: exp
                    for sym, exp in decision.target_exposures.items()
                    if sym in market_states
                }
                exec_force = tuple(
                    sym for sym in decision.force_flattened_symbols if sym in market_states
                )
                rebal_res = broker.execute_target_exposures(
                    bar_ms,
                    exec_targets,
                    force_flatten_symbols=exec_force,
                    reason="kill_switch" if decision.kill_switch_triggered else "rebalance",
                )
                rebalanced = True
                fold_rebalances += 1
                total_rebalance_count += 1
                bar_fill_count = len(rebal_res.fills)
                bar_fees = sum(f.fee for f in rebal_res.fills)
                bar_slippage = sum(f.slippage_cost for f in rebal_res.fills)
                if snap_pre.equity > 0.0:
                    bar_turnover = sum(f.notional for f in rebal_res.fills) / snap_pre.equity

                if is_fold_start:
                    transition_turnover = bar_turnover
                    transition_fees = bar_fees
                    transition_slippage = bar_slippage

                if record_attribution:
                    _append_attribution_rows(
                        attribution_rows,
                        bar_utc=bar_utc,
                        attribution=decision.attribution,
                    )
            elif record_attribution:
                held_attr = engine.attribute_held_bar(
                    decision_bar_ms=bar_ms,
                    symbols=panel.symbols,
                    universe_mask=panel.universe_mask[t_idx],
                    factor_values=bar_factor_slices,
                    current_exposures=cur_exposures,
                )
                _append_attribution_rows(
                    attribution_rows,
                    bar_utc=bar_utc,
                    attribution=held_attr,
                )

            snap_post = broker.get_account_snapshot()
            prev_equity = snap_post.equity
            if snap_post.equity > fold_peak_equity:
                fold_peak_equity = snap_post.equity
            if fold_peak_equity > 0.0:
                fold_dd = max(0.0, 1.0 - snap_post.equity / fold_peak_equity)
                if fold_dd > fold_max_dd:
                    fold_max_dd = fold_dd

            equity_rows.append(
                {
                    "decision_bar_ms": bar_ms,
                    "decision_bar_utc": bar_utc,
                    "fold_id": fold_spec.fold_id,
                    "wallet_balance": snap_post.wallet_balance,
                    "unrealized_pnl": snap_post.unrealized_pnl,
                    "equity": snap_post.equity,
                    "peak_equity": snap_post.peak_equity,
                    "drawdown": snap_post.drawdown,
                    "gross_leverage": snap_post.gross_leverage,
                    "net_exposure": snap_post.net_exposure,
                    "vol_scale": last_vol_scale,
                    "drawdown_scale": last_dd_scale,
                    "kill_switch_triggered": latched_kill_switch,
                    "liquidated": snap_post.liquidated,
                    "rebalanced": rebalanced,
                    "bar_fees": bar_fees,
                    "bar_slippage_cost": bar_slippage,
                    "bar_funding_pnl": bar_funding_pnl,
                    "bar_turnover": bar_turnover,
                    "fill_count": bar_fill_count,
                }
            )

        fold_equity_end = broker.get_account_snapshot().equity
        fold_ret = (fold_equity_end / fold_equity_start) - 1.0 if fold_equity_start > 0.0 else 0.0
        fold_results.append(
            WalkForwardFoldResult(
                spec=fold_spec,
                fit=fit,
                equity_start=fold_equity_start,
                equity_end=fold_equity_end,
                oos_return=fold_ret,
                oos_max_drawdown=fold_max_dd,
                oos_bars=fold_bar_count,
                rebalance_count=fold_rebalances,
                transition_turnover=transition_turnover,
                transition_fees=transition_fees,
                transition_slippage=transition_slippage,
                admitted_factors=active_fold_specs,
                discovery=active_fold_discovery,
            )
        )

    equity_curve = pd.DataFrame(equity_rows)
    attribution_frame = (
        pd.DataFrame(attribution_rows)
        if attribution_rows
        else pa.Table.from_pylist([], schema=ATTRIBUTION_SCHEMA).to_pandas()
    )
    final_snap = broker.get_account_snapshot()
    reconciliation = broker.reconcile()
    metrics = _compute_backtest_metrics(
        equity_curve=equity_curve,
        initial_equity=initial_equity,
        rebalance_count=total_rebalance_count,
        total_fills=len(broker.fills),
        final_snap=final_snap,
        kill_switch_triggered=latched_kill_switch,
    )
    backtest_result = BacktestResult(
        portfolio_name=portfolio_name,
        metrics=metrics,
        equity_curve=equity_curve,
        attribution_frame=attribution_frame,
        fills=broker.fills,
        funding_events=broker.funding_events,
        liquidation_events=broker.liquidation_events,
        reconciliation=reconciliation,
    )
    assert last_portfolio_cfg is not None
    locked_portfolio = replace(last_portfolio_cfg, name=portfolio_name)
    return backtest_result, tuple(fold_results), locked_portfolio


def fit_walk_forward_folds(
    *,
    ctx: LoadedMarketContext,
    fold_specs: Sequence[WalkForwardFoldSpec],
    combiner_config: CombinerConfig,
    sample_stride: int,
    fold_factor_specs: Sequence[Sequence[FactorSpec]] | None = None,
) -> tuple[FoldFactorFit, ...]:
    """Fit the interpretable combiner strictly inside each fold's purged+embargoed train slice."""
    if fold_factor_specs is not None and len(fold_factor_specs) != len(fold_specs):
        raise ValueError("fold_factor_specs length must match fold_specs length")
    labels = compute_forward_net_labels(
        ctx.panel,
        ctx.funding_schedule,
        horizon_hours=combiner_config.label_horizon_hours,
    )
    fits: list[FoldFactorFit] = []
    prev_weights: Mapping[str, float] | None = None
    for fold_pos, spec in enumerate(fold_specs):
        s_idx = spec.train_start_idx
        e_idx = spec.train_end_idx + 1
        active_specs = (
            tuple(fold_factor_specs[fold_pos])
            if fold_factor_specs is not None
            else ctx.factor_specs
        )
        train_factors = {
            fspec.name: ctx.factor_outputs[fspec.name][s_idx:e_idx] for fspec in active_specs
        }
        train_labels = labels.demeaned_labels[s_idx:e_idx]
        train_mask = ctx.panel.universe_mask[s_idx:e_idx]
        fit = fit_factor_combiner(
            factor_matrices=train_factors,
            demeaned_labels=train_labels,
            universe_mask=train_mask,
            config=combiner_config,
            prev_weights=prev_weights,
            sample_stride=sample_stride,
        )
        fits.append(fit)
        prev_weights = fit.factor_weights
    return tuple(fits)


def discover_and_fit_walk_forward_folds(
    *,
    ctx: LoadedMarketContext,
    fold_specs: Sequence[WalkForwardFoldSpec],
    discovery_config: FactorDiscoveryConfig,
    combiner_config: CombinerConfig,
    sample_stride: int,
) -> tuple[
    LoadedMarketContext,
    tuple[FoldFactorFit, ...],
    tuple[tuple[FactorSpec, ...], ...],
    tuple[FoldDiscoverySummary, ...],
]:
    """Run train-window-only Factor discovery, orthogonal admission, and combiner fit per fold."""
    labels = compute_forward_net_labels(
        ctx.panel,
        ctx.funding_schedule,
        horizon_hours=combiner_config.label_horizon_hours,
    )
    fits: list[FoldFactorFit] = []
    fold_admitted_specs: list[tuple[FactorSpec, ...]] = []
    fold_discoveries: list[FoldDiscoverySummary] = []
    all_admitted_by_name: dict[str, FactorSpec] = {}
    prev_weights: Mapping[str, float] | None = None

    for spec in fold_specs:
        s_idx = spec.train_start_idx
        e_idx_incl = spec.train_end_idx
        # Strictly isolate the training panel: zero validation/test rows enter discovery.
        train_panel = slice_factor_panel(ctx.panel, start_idx=s_idx, end_idx_incl=e_idx_incl)
        train_labels = labels.demeaned_labels[s_idx : e_idx_incl + 1]
        fold_seed = derive_fold_discovery_seed(discovery_config.seed, spec.fold_id)
        fold_disc_cfg = replace(discovery_config, seed=fold_seed)

        disc_summary = discover_factors_on_train_window(
            train_panel=train_panel,
            demeaned_labels=train_labels,
            config=fold_disc_cfg,
            seed_factors=ctx.factor_specs,
            sample_stride=sample_stride,
            fold_id=spec.fold_id,
        )
        if not disc_summary.admitted_factors:
            raise ResearchError(
                f"Purged Walk-Forward fold {spec.fold_id} admitted zero Factors under the "
                "configured discovery admission gate."
            )

        # Evaluate admitted Factors strictly on the isolated train_panel for combiner fitting.
        train_factors = evaluate_factor_catalog(disc_summary.admitted_factors, train_panel)
        fit = fit_factor_combiner(
            factor_matrices=train_factors,
            demeaned_labels=train_labels,
            universe_mask=train_panel.universe_mask,
            config=combiner_config,
            prev_weights=prev_weights,
            sample_stride=sample_stride,
        )
        fits.append(fit)
        fold_admitted_specs.append(disc_summary.admitted_factors)
        fold_discoveries.append(disc_summary)
        for fspec in disc_summary.admitted_factors:
            all_admitted_by_name.setdefault(fspec.name, fspec)
        prev_weights = fit.factor_weights

    # Causally evaluate any newly admitted Factors on the full panel for pure-CPU OOS replay.
    new_specs = tuple(
        fspec for name, fspec in all_admitted_by_name.items() if name not in ctx.factor_outputs
    )
    if new_specs:
        merged_outputs = dict(ctx.factor_outputs)
        merged_outputs.update(evaluate_factor_catalog(new_specs, ctx.panel))
        updated_ctx = replace(ctx, factor_outputs=merged_outputs)
    else:
        updated_ctx = ctx

    return updated_ctx, tuple(fits), tuple(fold_admitted_specs), tuple(fold_discoveries)


def resolve_discovery_extra_fields(config: ResearchConfig) -> tuple[str, ...]:
    """Return canonical market fields required when Factor discovery is enabled."""
    if config.discovery is None:
        return ()
    if config.discovery.candidate_fields is not None:
        return config.discovery.candidate_fields
    return tuple(sorted(CANONICAL_FIELDS))


def prepare_walk_forward_folds(
    *,
    ctx: LoadedMarketContext,
    fold_specs: Sequence[WalkForwardFoldSpec],
    config: ResearchConfig,
) -> tuple[
    LoadedMarketContext,
    tuple[FoldFactorFit, ...],
    tuple[tuple[FactorSpec, ...], ...] | None,
    tuple[FoldDiscoverySummary, ...] | None,
]:
    """Run either train-only Factor discovery + combiner fit or seed-only combiner fit."""
    if config.discovery is not None:
        return discover_and_fit_walk_forward_folds(
            ctx=ctx,
            fold_specs=fold_specs,
            discovery_config=config.discovery,
            combiner_config=config.combiner,
            sample_stride=config.rebalance_cadence_hours,
        )
    fold_fits = fit_walk_forward_folds(
        ctx=ctx,
        fold_specs=fold_specs,
        combiner_config=config.combiner,
        sample_stride=config.rebalance_cadence_hours,
    )
    return ctx, fold_fits, None, None


def run_purged_walk_forward(
    store: ParquetMarketStore,
    config: ResearchConfig,
    *,
    factor_specs: Sequence[FactorSpec] | None = None,
    clock: Clock | None = None,
) -> WalkForwardReplayOutput:
    """Run guarded Purged Walk-Forward (or one-shot Sealed Holdout fold when unlocked)."""
    active_factors = tuple(factor_specs) if factor_specs is not None else get_seed_factors()
    if not active_factors:
        raise ValueError("factor_specs must contain at least one FactorSpec")

    guard = SealedHoldoutGuard(config.holdout)
    bounds = guard.inspect_bounds(store)
    resolved_start, resolved_end = guard.resolve_window(
        bounds,
        start_utc=config.start_utc,
        end_utc=config.end_utc,
    )

    fingerprint = None
    if config.holdout.allow_final_unlock:
        factor_expressions = tuple(
            f"{spec.name}={format_factor(spec.expr)}" for spec in active_factors
        )
        fingerprint = guard.build_protocol_fingerprint(
            store=store,
            bounds=bounds,
            config_payload=config.to_dict(),
            factor_expressions=factor_expressions,
            clock=clock,
        )
        guard.verify_not_consumed(fingerprint, store=store)

    guarded_store = guard.guard_store(store, bounds)
    ctx = load_research_market_context(
        guarded_store,
        factor_specs=active_factors,
        extra_fields=resolve_discovery_extra_fields(config),
        universe_config=config.universe_config,
        use_dynamic_universe=config.use_dynamic_universe,
        start_utc=resolved_start,
        end_utc=resolved_end,
    )

    if config.holdout.allow_final_unlock:
        fold_specs: tuple[WalkForwardFoldSpec, ...] = (
            build_sealed_holdout_fold(
                ctx.panel.decision_bars_ms,
                holdout_start_ms=bounds.holdout_start_ms,
                wf_config=config.walk_forward,
                label_horizon_hours=config.combiner.label_horizon_hours,
            ),
        )
    else:
        fold_specs = build_purged_walk_forward_folds(
            ctx.panel.decision_bars_ms,
            config.walk_forward,
            label_horizon_hours=config.combiner.label_horizon_hours,
        )

    ctx, fold_fits, fold_factor_specs, fold_discoveries = prepare_walk_forward_folds(
        ctx=ctx,
        fold_specs=fold_specs,
        config=config,
    )

    portfolio_name = f"wf_{config.combiner.method}_{config.rebalance_cadence_hours}h"
    backtest, fold_results, locked_portfolio = replay_walk_forward_oos(
        ctx=ctx,
        fold_specs=fold_specs,
        fold_fits=fold_fits,
        portfolio_name=portfolio_name,
        risk_envelope=config.risk_envelope,
        cost_model=config.cost_model,
        initial_equity=config.initial_equity,
        rebalance_cadence_hours=config.rebalance_cadence_hours,
        record_attribution=True,
        fold_factor_specs=fold_factor_specs,
        fold_discoveries=fold_discoveries,
    )

    if config.holdout.allow_final_unlock and fingerprint is not None:
        guard.consume_final_unlock(fingerprint, store=store)

    return WalkForwardReplayOutput(
        folds=fold_results,
        backtest=backtest,
        locked_portfolio=locked_portfolio,
        holdout_bounds=bounds,
        panel_bars_ms=ctx.panel.decision_bars_ms,
    )
