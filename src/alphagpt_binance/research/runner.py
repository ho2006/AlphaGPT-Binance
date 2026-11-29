"""End-to-end offline research runner, report generator, and atomic artifact package export."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from alphagpt_binance.data.store import (
    ParquetMarketStore,
    commit_pending_files,
    rollback_pending_files,
    write_temp_json,
    write_temp_parquet,
)
from alphagpt_binance.execution.backtest_runner import (
    ATTRIBUTION_SCHEMA,
    BacktestMetrics,
    BacktestResult,
    _build_macro_reference_series,
)
from alphagpt_binance.factors import CANONICAL_FIELDS, FactorSpec, format_factor, get_seed_factors
from alphagpt_binance.portfolio import FactorPortfolioConfig
from alphagpt_binance.research.baselines import (
    BASELINE_NAMES,
    BaselineResult,
    run_baseline_suite,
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
    DiscoveryReportSummary,
    FoldDiscoverySummary,
    build_discovery_report_summary,
)
from alphagpt_binance.research.holdout import (
    HoldoutBounds,
    ProtocolFingerprint,
    SealedHoldoutGuard,
    format_utc_ms,
)
from alphagpt_binance.research.walk_forward import (
    ResearchConfig,
    WalkForwardFoldResult,
    WalkForwardFoldSpec,
    build_purged_walk_forward_folds,
    build_sealed_holdout_fold,
    discover_and_fit_walk_forward_folds,
    fit_walk_forward_folds,
    load_research_market_context,
    replay_walk_forward_oos,
)
from alphagpt_binance.runtime.clock import Clock

RESEARCH_EQUITY_CURVE_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("fold_id", pa.int32()),
        ("wallet_balance", pa.float64()),
        ("unrealized_pnl", pa.float64()),
        ("equity", pa.float64()),
        ("peak_equity", pa.float64()),
        ("drawdown", pa.float64()),
        ("gross_leverage", pa.float64()),
        ("net_exposure", pa.float64()),
        ("vol_scale", pa.float64()),
        ("drawdown_scale", pa.float64()),
        ("kill_switch_triggered", pa.bool_()),
        ("liquidated", pa.bool_()),
        ("rebalanced", pa.bool_()),
        ("bar_fees", pa.float64()),
        ("bar_slippage_cost", pa.float64()),
        ("bar_funding_pnl", pa.float64()),
        ("bar_turnover", pa.float64()),
        ("fill_count", pa.int32()),
    ]
)

BASELINE_EQUITY_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("candidate_equity", pa.float64()),
        ("btc_buy_and_hold_equity", pa.float64()),
        ("equal_weight_funding_carry_equity", pa.float64()),
        ("cross_sectional_momentum_equity", pa.float64()),
        ("equal_weight_seed_factors_equity", pa.float64()),
    ]
)

WALK_FORWARD_FOLDS_SCHEMA: pa.Schema = pa.schema(
    [
        ("fold_id", pa.int32()),
        ("train_start_ms", pa.int64()),
        ("train_start_utc", pa.string()),
        ("train_end_ms", pa.int64()),
        ("train_end_utc", pa.string()),
        ("max_train_label_end_ms", pa.int64()),
        ("max_train_label_end_utc", pa.string()),
        ("purge_hours", pa.int32()),
        ("embargo_hours", pa.int32()),
        ("test_start_ms", pa.int64()),
        ("test_start_utc", pa.string()),
        ("test_end_ms", pa.int64()),
        ("test_end_utc", pa.string()),
        ("equity_start", pa.float64()),
        ("equity_end", pa.float64()),
        ("oos_return", pa.float64()),
        ("oos_max_drawdown", pa.float64()),
        ("oos_bars", pa.int32()),
        ("rebalance_count", pa.int32()),
        ("transition_turnover", pa.float64()),
        ("transition_fees", pa.float64()),
        ("transition_slippage", pa.float64()),
        ("weights_json", pa.string()),
    ]
)


def _write_temp_text(content: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{uuid.uuid4().hex}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


@dataclass(frozen=True, slots=True)
class CostStressEntry:
    """Candidate Purged Walk-Forward metrics under scaled fee and slippage stress."""

    cost_multiplier: float
    metrics: BacktestMetrics
    net_return_vs_btc: float
    sharpe_vs_btc: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost_multiplier": self.cost_multiplier,
            "metrics": asdict(self.metrics),
            "net_return_vs_btc": self.net_return_vs_btc,
            "sharpe_vs_btc": self.sharpe_vs_btc,
        }


@dataclass(frozen=True, slots=True)
class CadenceComparisonEntry:
    """Candidate Purged Walk-Forward metrics evaluated at a specific Decision Bar cadence."""

    cadence_hours: int
    metrics: BacktestMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "cadence_hours": self.cadence_hours,
            "metrics": asdict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class ResearchResult:
    """Complete offline research, Purged Walk-Forward, Baseline Suite, and diagnostic output."""

    config: ResearchConfig
    protocol: ProtocolFingerprint
    holdout_bounds: HoldoutBounds
    candidate: BacktestResult
    locked_portfolio: FactorPortfolioConfig
    folds: tuple[WalkForwardFoldResult, ...]
    baselines: Mapping[str, BaselineResult]
    dsr: DsrDiagnostics
    cost_stress: Mapping[str, CostStressEntry]
    cadence_comparison: Mapping[str, CadenceComparisonEntry]
    yearly_breakdown: tuple[YearlyBreakdownRow, ...]
    regime_breakdown: tuple[RegimeBreakdownRow, ...]
    factor_attribution: tuple[FactorMarginalAttributionRow, ...]
    discovery: DiscoveryReportSummary | None = None

    def to_report_dict(self) -> dict[str, Any]:
        """Return a complete, deterministic, JSON-serializable structured research digest."""
        cand_m = self.candidate.metrics
        alpha_vs_baselines = {
            name: {
                "excess_total_return": cand_m.total_return - base.backtest.metrics.total_return,
                "excess_cagr": cand_m.cagr - base.backtest.metrics.cagr,
                "excess_daily_sharpe": cand_m.daily_sharpe - base.backtest.metrics.daily_sharpe,
                "drawdown_reduction": base.backtest.metrics.max_drawdown - cand_m.max_drawdown,
            }
            for name, base in self.baselines.items()
        }
        return {
            "protocol": self.protocol.to_dict(),
            "holdout_bounds": self.holdout_bounds.to_dict(),
            "config": self.config.to_dict(),
            "candidate": self.candidate.to_report_dict(),
            "alpha_vs_baselines": alpha_vs_baselines,
            "baselines": {name: res.to_summary_dict() for name, res in self.baselines.items()},
            "folds": [fold.to_dict() for fold in self.folds],
            "dsr": self.dsr.to_dict(),
            "cost_stress": {k: entry.to_dict() for k, entry in self.cost_stress.items()},
            "cadence_comparison": {
                k: entry.to_dict() for k, entry in self.cadence_comparison.items()
            },
            "yearly_breakdown": [row.to_dict() for row in self.yearly_breakdown],
            "regime_breakdown": [row.to_dict() for row in self.regime_breakdown],
            "factor_attribution": [row.to_dict() for row in self.factor_attribution],
            "discovery": self.discovery.to_dict() if self.discovery is not None else None,
        }

    def format_text_report(self) -> str:
        """Render a complete plain-text research, Baseline Suite, DSR, and stress digest."""
        cm = self.candidate.metrics
        lines = [
            (
                f"Research [{self.protocol.mode}] | {self.candidate.portfolio_name} | "
                f"OOS [{cm.start_utc} .. {cm.end_utc}] | Folds={len(self.folds)}"
            ),
            (
                f"Sealed Holdout [{self.holdout_bounds.holdout_start_utc} .. "
                f"{self.holdout_bounds.holdout_end_utc}] | "
                f"Protocol SHA-256={self.protocol.protocol_hash[:16]}"
            ),
            (
                f"Candidate: Return={cm.total_return:.2%} | CAGR={cm.cagr:.2%} | "
                f"Daily Sharpe={cm.daily_sharpe:.3f} | MaxDD={cm.max_drawdown:.2%} | "
                f"Turnover={cm.annualized_turnover:.2f}x/yr | Costs={cm.total_costs:,.2f} USDT"
            ),
            "Baseline Suite Comparison:",
        ]
        for bname in BASELINE_NAMES:
            bres = self.baselines[bname]
            bm = bres.backtest.metrics
            lines.append(
                f"  - {bres.label}: Return={bm.total_return:.2%} "
                f"(Delta={cm.total_return - bm.total_return:+.2%}) | "
                f"Sharpe={bm.daily_sharpe:.3f} "
                f"(Delta={cm.daily_sharpe - bm.daily_sharpe:+.3f}) | "
                f"MaxDD={bm.max_drawdown:.2%}"
            )
        lines.append(
            f"DSR (N={self.dsr.n_trials}): P(SR* > SR_0)={self.dsr.dsr_probability:.4f} "
            f"({'PASS' if self.dsr.passed else 'WARN'}) | "
            f"SR_0_ann={self.dsr.expected_max_sharpe_null_annualized:.3f}"
        )
        stress_parts = [
            f"{entry.cost_multiplier:.1f}x: Ret={entry.metrics.total_return:.2%} "
            f"Sharpe={entry.metrics.daily_sharpe:.3f}"
            for _, entry in sorted(self.cost_stress.items(), key=lambda kv: float(kv[0]))
        ]
        if stress_parts:
            lines.append("Cost Stress: " + " | ".join(stress_parts))
        cadence_parts = [
            f"{entry.cadence_hours}h: Ret={entry.metrics.total_return:.2%} "
            f"Sharpe={entry.metrics.daily_sharpe:.3f}"
            for _, entry in sorted(self.cadence_comparison.items(), key=lambda kv: int(kv[0]))
        ]
        if cadence_parts:
            lines.append("Cadence Comparison: " + " | ".join(cadence_parts))
        if self.yearly_breakdown:
            yr_parts = [
                f"{row.year}: {row.total_return:.2%} (Sharpe={row.daily_sharpe:.2f})"
                for row in self.yearly_breakdown
            ]
            lines.append("Yearly Breakdown: " + " | ".join(yr_parts))
        if self.factor_attribution:
            top_parts = [
                f"{row.factor_name}={row.gross_marginal_return:+.2%} (w={row.mean_weight:+.2f})"
                for row in self.factor_attribution[:5]
            ]
            lines.append("Top Factor Attribution: " + ", ".join(top_parts))
        if self.discovery is not None:
            d = self.discovery
            lines.append(
                f"Factor Discovery [{d.backend_used}, seed={d.seed}]: "
                f"Trials={d.total_trials_evaluated} (Unique={d.unique_candidate_expressions}, "
                f"DSR N={d.effective_trials_for_dsr}) | "
                f"Promoted={len(d.promoted_factors)} | Max|rho|<{d.max_pairwise_spearman:.2f}"
            )
            for pitem in d.promoted_factors[:5]:
                lines.append(
                    f"  - {pitem.name} [{pitem.source}, d={pitem.depth}]: "
                    f"{pitem.expression} (IC={pitem.mean_train_ic:+.4f}, "
                    f"ICIR={pitem.mean_train_icir:+.3f})"
                )
        return "\n".join(lines) + "\n"

    def format_markdown_report(self) -> str:
        """Render a comprehensive, auditable offline Markdown research report."""
        cm = self.candidate.metrics
        lines: list[str] = [
            f"# AlphaGPT-Binance Research Report: `{self.candidate.portfolio_name}`",
            "",
            "## Sealed Holdout & Protocol Metadata",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Mode | `{self.protocol.mode}` |",
            f"| OOS Window (UTC) | `{cm.start_utc}` .. `{cm.end_utc}` |",
            (
                f"| Sealed Holdout Window ({self.holdout_bounds.holdout_months}m) | "
                f"`{self.holdout_bounds.holdout_start_utc}` .. "
                f"`{self.holdout_bounds.holdout_end_utc}` |"
            ),
            (
                f"| Combiner / Window | `{self.config.combiner.method}` / "
                f"`{self.config.walk_forward.window_mode}` "
                f"(train={self.config.walk_forward.train_window_months}m, "
                f"test={self.config.walk_forward.test_window_months}m) |"
            ),
            (
                f"| Purge / Embargo / Label Horizon | "
                f"{self.config.walk_forward.purge_hours}h / "
                f"{self.config.walk_forward.embargo_hours}h / "
                f"{self.config.combiner.label_horizon_hours}h |"
            ),
            f"| Dataset SHA-256 | `{self.protocol.dataset_hash}` |",
            f"| Config SHA-256 | `{self.protocol.config_hash}` |",
            f"| Protocol SHA-256 | `{self.protocol.protocol_hash}` |",
            f"| Executed At (UTC) | `{self.protocol.executed_at_utc}` |",
            "",
            "## Baseline Suite Comparison (Identical OOS Window, Universe & Cost Model)",
            "",
            (
                "| Portfolio / Baseline | Total Return | CAGR | Daily Sharpe | Calmar | Max DD | "
                "Ann. Vol | Ann. Turnover | Total Costs (USDT) | Funding PnL (USDT) | Liq. |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]

        def _row(label: str, m: BacktestMetrics) -> str:
            return (
                f"| {label} | {m.total_return:.2%} | {m.cagr:.2%} | {m.daily_sharpe:.3f} | "
                f"{m.calmar:.3f} | {m.max_drawdown:.2%} | {m.annualized_volatility:.2%} | "
                f"{m.annualized_turnover:.2f}x | {m.total_costs:,.2f} | "
                f"{m.total_funding_pnl:+,.2f} | {m.liquidation_count} |"
            )

        lines.append(_row(f"**Candidate (`{self.candidate.portfolio_name}`)**", cm))
        for bname in BASELINE_NAMES:
            bres = self.baselines[bname]
            lines.append(_row(bres.label, bres.backtest.metrics))

        lines.extend(
            [
                "",
                "## Purged Walk-Forward Fold Summary",
                "",
                (
                    "| Fold | Train Window (UTC) | Max Train Label End | Gap (Purge+Embargo) | "
                    "Test Window (UTC) | OOS Return | Fold Max DD | Switch Turnover | "
                    "Switch Costs (USDT) |"
                ),
                "| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for fold in self.folds:
            s = fold.spec
            switch_cost = fold.transition_fees + fold.transition_slippage
            lines.append(
                f"| {s.fold_id} | `{format_utc_ms(s.train_start_ms)}` .. "
                f"`{format_utc_ms(s.train_end_ms)}` | "
                f"`{format_utc_ms(s.max_train_label_end_ms)}` | "
                f"{s.purge_hours}h + {s.embargo_hours}h | "
                f"`{format_utc_ms(s.test_start_ms)}` .. `{format_utc_ms(s.test_end_ms)}` | "
                f"{fold.oos_return:.2%} | {fold.oos_max_drawdown:.2%} | "
                f"{fold.transition_turnover:.2f}x | {switch_cost:,.2f} |"
            )

        dsr_status = "PASS" if self.dsr.passed else "WARN"
        lines.extend(
            [
                "",
                "## Deflated Sharpe Ratio (DSR) Multiple-Testing Diagnostics",
                "",
                "| Diagnostic | Value |",
                "| --- | ---: |",
                (
                    f"| Observed Daily Sharpe (Annualized) | "
                    f"{self.dsr.observed_sharpe_annualized:.3f} |"
                ),
                (
                    f"| Expected Max Null Sharpe (Annualized) | "
                    f"{self.dsr.expected_max_sharpe_null_annualized:.3f} |"
                ),
                f"| Daily Return Skewness | {self.dsr.skewness:.3f} |",
                f"| Daily Return Kurtosis | {self.dsr.kurtosis:.3f} |",
                f"| Daily Observations (T) | {self.dsr.n_observations} |",
                f"| Effective Trial Count (N) | {self.dsr.n_trials} |",
                f"| DSR Probability `P(SR* > SR_0)` | {self.dsr.dsr_probability:.4f} |",
                f"| Status (threshold {self.dsr.pass_threshold:.2f}) | {dsr_status} |",
                "",
                "## Cost Stress Test (1.0x / 1.5x / 2.0x Fee & Slippage)",
                "",
                (
                    "| Cost Multiplier | Total Return | CAGR | Daily Sharpe | Max DD | "
                    "Total Costs (USDT) | Excess Return vs BTC |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        btc_ret = self.baselines["btc_buy_and_hold"].backtest.metrics.total_return
        lines.append(
            f"| 1.0x (Base) | {cm.total_return:.2%} | {cm.cagr:.2%} | {cm.daily_sharpe:.3f} | "
            f"{cm.max_drawdown:.2%} | {cm.total_costs:,.2f} | {cm.total_return - btc_ret:+.2%} |"
        )
        for key in sorted(self.cost_stress, key=lambda s: float(s)):
            entry = self.cost_stress[key]
            em = entry.metrics
            lines.append(
                f"| {entry.cost_multiplier:.1f}x | {em.total_return:.2%} | {em.cagr:.2%} | "
                f"{em.daily_sharpe:.3f} | {em.max_drawdown:.2%} | {em.total_costs:,.2f} | "
                f"{entry.net_return_vs_btc:+.2%} |"
            )

        lines.extend(
            [
                "",
                "## Decision Bar Cadence Comparison (1h / 4h / 8h)",
                "",
                (
                    "| Cadence | Total Return | CAGR | Daily Sharpe | Max DD | "
                    "Ann. Turnover | Total Costs (USDT) |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in sorted(self.cadence_comparison, key=lambda s: int(s)):
            centry = self.cadence_comparison[key]
            m = centry.metrics
            marker = (
                " (Selected)" if centry.cadence_hours == self.config.rebalance_cadence_hours else ""
            )
            lines.append(
                f"| {centry.cadence_hours}h{marker} | {m.total_return:.2%} | {m.cagr:.2%} | "
                f"{m.daily_sharpe:.3f} | {m.max_drawdown:.2%} | {m.annualized_turnover:.2f}x | "
                f"{m.total_costs:,.2f} |"
            )

        lines.extend(
            [
                "",
                "## Yearly Breakdown (UTC Calendar Years)",
                "",
                (
                    "| Year | Bars | Candidate Return | Daily Sharpe | Max DD | Ann. Vol | "
                    "Turnover | BTC Return | Excess vs BTC |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for yrow in self.yearly_breakdown:
            btc_str = f"{yrow.btc_return:.2%}" if yrow.btc_return is not None else "n/a"
            exc_str = (
                f"{yrow.excess_return_vs_btc:+.2%}"
                if yrow.excess_return_vs_btc is not None
                else "n/a"
            )
            lines.append(
                f"| {yrow.year} | {yrow.decision_bar_count} | {yrow.total_return:.2%} | "
                f"{yrow.daily_sharpe:.3f} | {yrow.max_drawdown:.2%} | "
                f"{yrow.annualized_volatility:.2%} | {yrow.total_turnover:.2f}x | "
                f"{btc_str} | {exc_str} |"
            )

        lines.extend(
            [
                "",
                "## Bull / Bear Regime Breakdown (Causal BTC 30d Trend)",
                "",
                (
                    "| Regime | Bars | Time Share | Compounded Return | Ann. Return | "
                    "Daily Sharpe | Max DD | Mean Bar Turnover |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rrow in self.regime_breakdown:
            lines.append(
                f"| {rrow.regime.capitalize()} | {rrow.decision_bar_count} | "
                f"{rrow.share_of_bars:.1%} | {rrow.compounded_return:.2%} | "
                f"{rrow.annualized_return:.2%} | {rrow.daily_sharpe:.3f} | "
                f"{rrow.max_drawdown:.2%} | {rrow.mean_bar_turnover:.4f}x |"
            )

        lines.extend(
            [
                "",
                "## Factor Marginal Return Attribution",
                "",
                (
                    "| Factor | Mean Weight | Weight Std | Mean Train IC | Mean Train ICIR | "
                    "Exposure Share | Gross Marginal Return | Net Marginal Est. |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for frow in self.factor_attribution:
            lines.append(
                f"| `{frow.factor_name}` | {frow.mean_weight:+.4f} | {frow.weight_std:.4f} | "
                f"{frow.mean_train_ic:+.4f} | {frow.mean_train_icir:+.3f} | "
                f"{frow.exposure_share:.1%} | {frow.gross_marginal_return:+.2%} | "
                f"{frow.net_marginal_return_est:+.2%} |"
            )

        if self.discovery is not None:
            d = self.discovery
            lines.extend(
                [
                    "",
                    "## Symbolic Factor Discovery & Orthogonal Admission Gate",
                    "",
                    "| Field | Value |",
                    "| --- | --- |",
                    f"| Batch Evaluation Backend | `{d.backend_used}` |",
                    f"| Deterministic Seed | `{d.seed}` |",
                    f"| Max AST Depth | `{d.max_depth}` |",
                    (
                        f"| Orthogonal Gate Threshold | "
                        f"`|Spearman rho| < {d.max_pairwise_spearman:.2f}` |"
                    ),
                    f"| Total Candidate Evaluations (All Folds) | {d.total_trials_evaluated} |",
                    f"| Unique Candidate Expressions | {d.unique_candidate_expressions} |",
                    f"| Effective Trials Reported to DSR | {d.effective_trials_for_dsr} |",
                    f"| Promoted Unique Factors | {len(d.promoted_factors)} |",
                    "",
                    "### Promoted Factor Expressions & Train/OOS Diagnostics",
                    "",
                    (
                        "| Factor | Source | Depth | Folds | Mean Train IC | Mean Train ICIR | "
                        "Sign Consistency | Mean Turnover | Gross Marginal Return | Formula |"
                    ),
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for pitem in d.promoted_factors:
                lines.append(
                    f"| `{pitem.name}` | `{pitem.source}` | {pitem.depth} | "
                    f"{pitem.folds_promoted} | {pitem.mean_train_ic:+.4f} | "
                    f"{pitem.mean_train_icir:+.3f} | {pitem.mean_subperiod_consistency:.1%} | "
                    f"{pitem.mean_factor_turnover:.3f} | {pitem.gross_marginal_return:+.2%} | "
                    f"`{pitem.expression}` |"
                )

            lines.extend(
                [
                    "",
                    "### Per-Fold Discovery & Orthogonal Gate Summary",
                    "",
                    (
                        "| Fold | Evaluated | Strict Gate Passed | Admitted | "
                        "Max Pairwise `|rho|` | Rejections |"
                    ),
                    "| ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for fdisc in d.fold_summaries:
                rej_str = (
                    ", ".join(f"{k}={v}" for k, v in sorted(fdisc.rejection_counts.items()))
                    if fdisc.rejection_counts
                    else "none"
                )
                lines.append(
                    f"| {fdisc.fold_id} | {fdisc.total_candidates_evaluated} | "
                    f"{fdisc.strict_gate_passed_count} | {len(fdisc.admitted_factors)} | "
                    f"{fdisc.max_admitted_pairwise_spearman:.3f} | {rej_str} |"
                )

        lines.append("")
        return "\n".join(lines)

    def _baseline_equity_frame(self) -> pd.DataFrame:
        base_df = self.candidate.equity_curve[
            ["decision_bar_ms", "decision_bar_utc", "equity"]
        ].copy()
        base_df = base_df.rename(columns={"equity": "candidate_equity"})
        for bname in BASELINE_NAMES:
            base_df[f"{bname}_equity"] = (
                self.baselines[bname].backtest.equity_curve["equity"].to_numpy(copy=True)
            )
        return base_df

    def _folds_frame(self) -> pd.DataFrame:
        rows = [
            {
                "fold_id": f.spec.fold_id,
                "train_start_ms": f.spec.train_start_ms,
                "train_start_utc": format_utc_ms(f.spec.train_start_ms),
                "train_end_ms": f.spec.train_end_ms,
                "train_end_utc": format_utc_ms(f.spec.train_end_ms),
                "max_train_label_end_ms": f.spec.max_train_label_end_ms,
                "max_train_label_end_utc": format_utc_ms(f.spec.max_train_label_end_ms),
                "purge_hours": f.spec.purge_hours,
                "embargo_hours": f.spec.embargo_hours,
                "test_start_ms": f.spec.test_start_ms,
                "test_start_utc": format_utc_ms(f.spec.test_start_ms),
                "test_end_ms": f.spec.test_end_ms,
                "test_end_utc": format_utc_ms(f.spec.test_end_ms),
                "equity_start": f.equity_start,
                "equity_end": f.equity_end,
                "oos_return": f.oos_return,
                "oos_max_drawdown": f.oos_max_drawdown,
                "oos_bars": f.oos_bars,
                "rebalance_count": f.rebalance_count,
                "transition_turnover": f.transition_turnover,
                "transition_fees": f.transition_fees,
                "transition_slippage": f.transition_slippage,
                "weights_json": json.dumps(f.fit.factor_weights, sort_keys=True),
            }
            for f in self.folds
        ]
        return pd.DataFrame(rows)

    def export(self, output_dir: Path | str) -> dict[str, Path]:
        """Atomically export the full offline research artifact package."""
        root = Path(output_dir)
        targets = {
            "report": root / "report.md",
            "metrics": root / "metrics.json",
            "equity_curve": root / "equity_curve.parquet",
            "baseline_equity_curves": root / "baseline_equity_curves.parquet",
            "factor_attribution": root / "factor_attribution.parquet",
            "walk_forward_folds": root / "walk_forward_folds.parquet",
            "locked_portfolio": root / "locked_portfolio.json",
        }
        if self.discovery is not None:
            targets["discovered_factors"] = root / "discovered_factors.json"
        pending: list[tuple[Path, Path]] = []
        try:
            parquet_jobs: tuple[tuple[str, pd.DataFrame, pa.Schema], ...] = (
                ("equity_curve", self.candidate.equity_curve, RESEARCH_EQUITY_CURVE_SCHEMA),
                ("baseline_equity_curves", self._baseline_equity_frame(), BASELINE_EQUITY_SCHEMA),
                ("factor_attribution", self.candidate.attribution_frame, ATTRIBUTION_SCHEMA),
                ("walk_forward_folds", self._folds_frame(), WALK_FORWARD_FOLDS_SCHEMA),
            )
            for key, frame, schema in parquet_jobs:
                target = targets[key]
                pending.append((write_temp_parquet(frame, target, schema), target))
            pending.append(
                (write_temp_json(self.to_report_dict(), targets["metrics"]), targets["metrics"])
            )
            if self.discovery is not None:
                pending.append(
                    (
                        write_temp_json(self.discovery.to_dict(), targets["discovered_factors"]),
                        targets["discovered_factors"],
                    )
                )
            pending.append(
                (
                    _write_temp_text(self.format_markdown_report(), targets["report"]),
                    targets["report"],
                )
            )
            pending.append(
                (
                    _write_temp_text(
                        self.locked_portfolio.to_json() + "\n", targets["locked_portfolio"]
                    ),
                    targets["locked_portfolio"],
                )
            )
            commit_pending_files(pending)
        except Exception:
            rollback_pending_files(pending)
            raise
        return targets


def run_research(
    store: ParquetMarketStore,
    config: ResearchConfig,
    *,
    factor_specs: Sequence[FactorSpec] | None = None,
    clock: Clock | None = None,
) -> ResearchResult:
    """Execute full guarded Purged Walk-Forward research, Baseline Suite, and diagnostics."""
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

    factor_expressions = tuple(f"{spec.name}={format_factor(spec.expr)}" for spec in active_factors)
    protocol = guard.build_protocol_fingerprint(
        store=store,
        bounds=bounds,
        config_payload=config.to_dict(),
        factor_expressions=factor_expressions,
        clock=clock,
    )
    if config.holdout.allow_final_unlock:
        guard.verify_not_consumed(protocol, store=store)

    guarded_store = guard.guard_store(store, bounds)
    seed_baseline_specs = get_seed_factors()
    extra_fields: tuple[str, ...] = ()
    if config.discovery is not None:
        extra_fields = (
            config.discovery.candidate_fields
            if config.discovery.candidate_fields is not None
            else tuple(sorted(CANONICAL_FIELDS))
        )
    ctx = load_research_market_context(
        guarded_store,
        factor_specs=active_factors,
        extra_factor_specs=seed_baseline_specs,
        extra_fields=extra_fields,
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

    fold_factor_specs: tuple[tuple[FactorSpec, ...], ...] | None = None
    fold_discoveries: tuple[FoldDiscoverySummary, ...] | None = None
    if config.discovery is not None:
        ctx, fold_fits, fold_factor_specs, fold_discoveries = discover_and_fit_walk_forward_folds(
            ctx=ctx,
            fold_specs=fold_specs,
            discovery_config=config.discovery,
            combiner_config=config.combiner,
            sample_stride=config.rebalance_cadence_hours,
        )
        portfolio_name = f"wf_disc_{config.combiner.method}_{config.rebalance_cadence_hours}h"
    else:
        fold_fits = fit_walk_forward_folds(
            ctx=ctx,
            fold_specs=fold_specs,
            combiner_config=config.combiner,
            sample_stride=config.rebalance_cadence_hours,
        )
        portfolio_name = f"wf_{config.combiner.method}_{config.rebalance_cadence_hours}h"

    candidate_bt, fold_results, locked_portfolio = replay_walk_forward_oos(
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

    oos_start_idx = fold_specs[0].test_start_idx
    oos_end_idx = fold_specs[-1].test_end_idx

    # Mandatory Baseline Suite on the exact same OOS window, Universe, and CostModelConfig.
    baselines = run_baseline_suite(
        ctx=ctx,
        oos_start_idx=oos_start_idx,
        oos_end_idx=oos_end_idx,
        initial_equity=config.initial_equity,
        cost_model=config.cost_model,
        risk_envelope=config.risk_envelope,
        rebalance_cadence_hours=config.rebalance_cadence_hours,
        seed_factor_catalog=seed_baseline_specs,
    )
    btc_bt = baselines["btc_buy_and_hold"].backtest

    # Cost stress tests (e.g. 1.5x and 2.0x fee & slippage multipliers).
    cost_stress: dict[str, CostStressEntry] = {}
    for mult in config.cost_stress_multipliers:
        stress_cost = replace(
            config.cost_model,
            cost_multiplier=config.cost_model.cost_multiplier * mult,
        )
        stress_bt, _sf, _scfg = replay_walk_forward_oos(
            ctx=ctx,
            fold_specs=fold_specs,
            fold_fits=fold_fits,
            portfolio_name=f"{portfolio_name}_cost_{mult:.1f}x",
            risk_envelope=config.risk_envelope,
            cost_model=stress_cost,
            initial_equity=config.initial_equity,
            rebalance_cadence_hours=config.rebalance_cadence_hours,
            record_attribution=False,
            fold_factor_specs=fold_factor_specs,
        )
        key = f"{mult:g}"
        cost_stress[key] = CostStressEntry(
            cost_multiplier=mult,
            metrics=stress_bt.metrics,
            net_return_vs_btc=stress_bt.metrics.total_return - btc_bt.metrics.total_return,
            sharpe_vs_btc=stress_bt.metrics.daily_sharpe - btc_bt.metrics.daily_sharpe,
        )

    # Decision Bar cadence comparison (1h / 4h / 8h), re-fitting each cadence at its own stride.
    cadence_comparison: dict[str, CadenceComparisonEntry] = {}
    for cadence in config.cadence_comparison_hours:
        if cadence == config.rebalance_cadence_hours:
            cadence_metrics = candidate_bt.metrics
        else:
            cad_fits = fit_walk_forward_folds(
                ctx=ctx,
                fold_specs=fold_specs,
                combiner_config=config.combiner,
                sample_stride=cadence,
                fold_factor_specs=fold_factor_specs,
            )
            cad_bt, _cf, _ccfg = replay_walk_forward_oos(
                ctx=ctx,
                fold_specs=fold_specs,
                fold_fits=cad_fits,
                portfolio_name=f"wf_{config.combiner.method}_{cadence}h",
                risk_envelope=config.risk_envelope,
                cost_model=config.cost_model,
                initial_equity=config.initial_equity,
                rebalance_cadence_hours=cadence,
                record_attribution=False,
                fold_factor_specs=fold_factor_specs,
            )
            cadence_metrics = cad_bt.metrics
        cadence_comparison[str(cadence)] = CadenceComparisonEntry(
            cadence_hours=cadence,
            metrics=cadence_metrics,
        )

    # Statistical & attribution diagnostics.
    factor_attribution = compute_factor_marginal_attribution(
        attribution_frame=candidate_bt.attribution_frame,
        panel=ctx.panel,
        funding_schedule=ctx.funding_schedule,
        fold_fits=fold_fits,
        equity_curve=candidate_bt.equity_curve,
        initial_equity=config.initial_equity,
    )

    discovery_summary: DiscoveryReportSummary | None = None
    if config.discovery is not None and fold_discoveries is not None:
        attr_map = {
            row.factor_name: (row.gross_marginal_return, row.net_marginal_return_est)
            for row in factor_attribution
        }
        discovery_summary = build_discovery_report_summary(
            config=config.discovery,
            fold_discoveries=fold_discoveries,
            factor_attribution_map=attr_map,
        )

    daily_rets = extract_daily_returns(
        candidate_bt.equity_curve,
        initial_equity=config.initial_equity,
    )
    if config.trial_count is not None:
        effective_trials = config.trial_count
    elif discovery_summary is not None:
        effective_trials = discovery_summary.effective_trials_for_dsr
    else:
        effective_trials = max(1, len(active_factors))
    dsr = compute_deflated_sharpe_ratio(daily_rets, n_trials=effective_trials)

    yearly_breakdown = compute_yearly_breakdown(
        candidate_bt.equity_curve,
        btc_equity_curve=btc_bt.equity_curve,
        initial_equity=config.initial_equity,
    )
    ref_prices = _build_macro_reference_series(
        symbols=ctx.panel.symbols,
        close_matrix=ctx.panel.get_field("close"),
        universe_mask=ctx.panel.universe_mask,
        reference_symbol="BTCUSDT",
    )
    regime_breakdown = compute_bull_bear_regime_breakdown(
        candidate_bt.equity_curve,
        reference_prices=ref_prices,
        reference_bars_ms=ctx.panel.decision_bars_ms,
        initial_equity=config.initial_equity,
    )

    # Record one-shot Sealed Holdout consumption strictly after successful completion.
    if config.holdout.allow_final_unlock:
        guard.consume_final_unlock(protocol, store=store)

    return ResearchResult(
        config=config,
        protocol=protocol,
        holdout_bounds=bounds,
        candidate=candidate_bt,
        locked_portfolio=locked_portfolio,
        folds=fold_results,
        baselines=baselines,
        dsr=dsr,
        cost_stress=cost_stress,
        cadence_comparison=cadence_comparison,
        yearly_breakdown=yearly_breakdown,
        regime_breakdown=regime_breakdown,
        factor_attribution=factor_attribution,
        discovery=discovery_summary,
    )
