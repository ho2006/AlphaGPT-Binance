"""Unified CLI entry point for AlphaGPT-Binance."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TextIO, cast

from alphagpt_binance import __version__
from alphagpt_binance.data import (
    DataEndpoints,
    DataError,
    DataSyncConfig,
    ParquetMarketStore,
    UniverseConfig,
    build_dynamic_universe,
    sync_usdm_data,
)
from alphagpt_binance.data.models import (
    DEFAULT_REST_BASE_URL,
    DEFAULT_VISION_BASE_URL,
    DEFAULT_VISION_S3_URL,
)
from alphagpt_binance.execution import (
    WEBHOOK_PROVIDERS,
    BacktestConfig,
    CostModelConfig,
    DryRunConfig,
    ExecutionError,
    KillSwitchConfig,
    LiveBrokerConfig,
    LiveMode,
    LiveRunConfig,
    SQLiteAuditLedger,
    WebhookConfig,
    WebhookProvider,
    acknowledge_kill_switch,
    run_backtest,
    run_dry_run,
    run_live_trading,
)
from alphagpt_binance.factors import FactorError, FactorSpec, get_seed_factor, get_seed_factors
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorWeight,
    MacroOffsetConfig,
    PortfolioError,
    RiskEnvelopeConfig,
    load_portfolio_config,
)
from alphagpt_binance.research import (
    COMBINER_METHODS,
    CombinerConfig,
    FactorAdmissionConfig,
    FactorDiscoveryConfig,
    ResearchConfig,
    ResearchError,
    SealedHoldoutPolicy,
    WalkForwardConfig,
    research_dependencies_available,
    run_research,
)
from alphagpt_binance.runtime import (
    DEFAULT_WS_BASE_URL,
    Clock,
    HttpTransport,
    HttpTransportError,
    HttpxTransport,
    MarketStream,
    MarketStreamError,
    SystemClock,
    UserDataStream,
    WebSocketMarketStream,
    WebSocketUserDataStream,
    ensure_utc,
)

COMMAND_NAMES: tuple[str, ...] = (
    "health",
    "data",
    "research",
    "backtest",
    "trade",
    "status",
)

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Injected outer runtime seams supplied to CLI commands."""

    clock: Clock
    http: HttpTransport
    market_stream: MarketStream | None = None
    environ: Mapping[str, str] = field(default_factory=dict)
    user_stream: UserDataStream | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "environ", MappingProxyType(dict(self.environ)))


@dataclass(frozen=True, slots=True)
class HealthStatus:
    """Typed runtime health snapshot emitted by `health`."""

    status: str
    version: str
    python: str
    runtime_mode: str
    research_extra_available: bool
    timestamp_utc: str
    commands: tuple[str, ...]


def _parse_cli_utc_bound(
    raw: str,
    *,
    is_end: bool,
    clamp_to_now_utc: datetime | None = None,
) -> datetime | None:
    text = raw.strip()
    if _DATE_ONLY_RE.match(text):
        parsed_date = date.fromisoformat(text)
        start_of_day = datetime(parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=UTC)
        if not is_end:
            return start_of_day
        if clamp_to_now_utc is not None:
            today_utc = clamp_to_now_utc.date()
            if parsed_date > today_utc:
                raise ValueError(
                    f"End date {text} exceeds current UTC date {today_utc.isoformat()}"
                )
            if parsed_date == today_utc:
                return None
        return start_of_day + timedelta(days=1)

    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid UTC date or ISO-8601 datetime {raw!r}; "
            "expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(
            f"ISO-8601 datetime {raw!r} must include a timezone offset or trailing 'Z'"
        )
    return ensure_utc(dt)


def _parse_symbols_arg(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    parsed = tuple(part.strip().upper() for part in raw.split(",") if part.strip())
    if not parsed:
        raise ValueError("--symbols must contain at least one contract name")
    return parsed


def _add_universe_config_args(
    parser: argparse.ArgumentParser,
    *,
    frequency_flag: str,
    frequency_dest: str,
) -> None:
    parser.add_argument(
        frequency_flag,
        dest=frequency_dest,
        choices=("weekly", "monthly"),
        default="weekly",
        help="Dynamic Universe rebalance cadence at UTC 00:00 boundaries (default: weekly).",
    )
    parser.add_argument(
        "--enter-rank",
        type=int,
        default=25,
        help="Maximum rolling quote-volume rank required to enter the Universe (default: 25).",
    )
    parser.add_argument(
        "--exit-rank",
        type=int,
        default=35,
        help="Maximum rolling quote-volume rank retained before exiting (default: 35).",
    )
    parser.add_argument(
        "--min-listing-days",
        type=int,
        default=30,
        help="Minimum continuous listing age in days before eligibility (default: 30).",
    )
    parser.add_argument(
        "--volume-lookback-days",
        type=int,
        default=30,
        help="Rolling quote-volume ranking lookback window in days (default: 30).",
    )
    parser.add_argument(
        "--delisting-lead-hours",
        type=int,
        default=24,
        help="Advance hours before scheduled delisting to trigger forced flattening (default: 24).",
    )


def _universe_config_from_args(
    args: argparse.Namespace,
    *,
    frequency_attr: str,
) -> UniverseConfig:
    return UniverseConfig(
        frequency=getattr(args, frequency_attr),
        enter_rank=int(args.enter_rank),
        exit_rank=int(args.exit_rank),
        min_listing_days=int(args.min_listing_days),
        volume_lookback_days=int(args.volume_lookback_days),
        delisting_lead_hours=int(args.delisting_lead_hours),
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser and register all command groups."""
    parser = argparse.ArgumentParser(
        prog="alphagpt-binance",
        description=(
            "Binance USD-M perpetual futures interpretable Factor research, "
            "Purged Walk-Forward validation, and unified Broker execution."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"alphagpt-binance {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    health_parser = subparsers.add_parser(
        "health",
        help="Check runtime health, pure-CPU readiness, and optional research extra status.",
    )
    health_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit health diagnostics as JSON.",
    )

    data_parser = subparsers.add_parser(
        "data",
        help="Synchronize Binance USD-M Parquet market data and inspect the dynamic Universe.",
    )
    data_subparsers = data_parser.add_subparsers(dest="data_command", required=True)

    data_sync_parser = data_subparsers.add_parser(
        "sync",
        help=(
            "Synchronize Binance Vision archives and USD-M public REST data into "
            "a validated partitioned Parquet store."
        ),
    )
    data_sync_parser.add_argument(
        "--store",
        default="data/usdm",
        help="Root directory of the partitioned Parquet market store (default: data/usdm).",
    )
    data_sync_parser.add_argument(
        "--start",
        default=None,
        help="Inclusive UTC start date (YYYY-MM-DD) or ISO-8601 datetime.",
    )
    data_sync_parser.add_argument(
        "--end",
        default=None,
        help=(
            "UTC end date (YYYY-MM-DD, end-of-day inclusive) or exclusive ISO-8601 "
            "Decision Bar boundary (defaults to latest closed Decision Bar)."
        ),
    )
    data_sync_parser.add_argument(
        "--symbols",
        default=None,
        help=(
            "Comma-separated USD-M perpetual contracts to sync "
            "(omit to auto-discover all historical contracts including delisted ones)."
        ),
    )
    data_sync_parser.add_argument(
        "--vision-base-url",
        default=DEFAULT_VISION_BASE_URL,
        help="Base URL for Binance Vision archive downloads.",
    )
    data_sync_parser.add_argument(
        "--vision-s3-url",
        default=DEFAULT_VISION_S3_URL,
        help="S3 listing URL for Binance Vision contract discovery.",
    )
    data_sync_parser.add_argument(
        "--rest-base-url",
        default=DEFAULT_REST_BASE_URL,
        help="Base URL for Binance USD-M public REST endpoints.",
    )
    data_sync_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch and re-validate the requested range instead of resuming incrementally.",
    )
    data_sync_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the data sync summary as JSON.",
    )

    data_universe_parser = data_subparsers.add_parser(
        "universe",
        help="Inspect and export the causal dynamic Universe schedule, turnover, and events.",
    )
    data_universe_parser.add_argument(
        "--store",
        default="data/usdm",
        help="Root directory of the partitioned Parquet market store (default: data/usdm).",
    )
    data_universe_parser.add_argument(
        "--start",
        default=None,
        help="Inclusive UTC start date (YYYY-MM-DD) or ISO-8601 Decision Bar boundary.",
    )
    data_universe_parser.add_argument(
        "--end",
        default=None,
        help="Inclusive UTC end date (YYYY-MM-DD, end-of-day) or ISO-8601 Decision Bar boundary.",
    )
    _add_universe_config_args(
        data_universe_parser,
        frequency_flag="--frequency",
        frequency_dest="frequency",
    )
    data_universe_parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory to export Universe Parquet masks, schedule, events, and summary.",
    )
    data_universe_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the Universe schedule, events, and summary as JSON.",
    )

    research_parser = subparsers.add_parser(
        "research",
        help=(
            "Run Purged Walk-Forward validation, Baseline Suite evaluation, "
            "and Sealed Holdout guard."
        ),
    )
    research_parser.add_argument(
        "--store",
        default="data/usdm",
        help="Root directory of the partitioned Parquet market store (default: data/usdm).",
    )
    research_parser.add_argument(
        "--seed-factors",
        default=None,
        help=(
            "Optional comma-separated curated seed Factor names "
            "(default: full curated seed catalog)."
        ),
    )
    research_parser.add_argument(
        "--combiner",
        choices=COMBINER_METHODS,
        default="ridge",
        help="Interpretable rolling Factor combiner (default: ridge).",
    )
    research_parser.add_argument(
        "--l2-alpha",
        type=float,
        default=1.0,
        help="L2 regularization strength for ridge/elastic_net/turnover_aware (default: 1.0).",
    )
    research_parser.add_argument(
        "--l1-ratio",
        type=float,
        default=0.5,
        help="L1 mix ratio in [0, 1] for elastic_net combiner (default: 0.5).",
    )
    research_parser.add_argument(
        "--turnover-penalty",
        type=float,
        default=0.05,
        help="Fold-to-fold weight turnover penalty for turnover_aware combiner (default: 0.05).",
    )
    research_parser.add_argument(
        "--factor-turnover-penalty",
        type=float,
        default=0.10,
        help="Per-Factor signal turnover penalty for turnover_aware combiner (default: 0.10).",
    )
    research_parser.add_argument(
        "--label-horizon-hours",
        type=int,
        default=24,
        help="Forward holding-period net return label horizon in hours (default: 24).",
    )
    research_parser.add_argument(
        "--train-months",
        type=int,
        default=24,
        help="Purged Walk-Forward training window in calendar months (default: 24).",
    )
    research_parser.add_argument(
        "--test-months",
        type=int,
        default=3,
        help="Purged Walk-Forward OOS test window in calendar months (default: 3).",
    )
    research_parser.add_argument(
        "--window-mode",
        choices=("expanding", "rolling"),
        default="expanding",
        help="Purged Walk-Forward training window progression mode (default: expanding).",
    )
    research_parser.add_argument(
        "--purge-hours",
        type=int,
        default=24,
        help="Purge isolation gap in hours (>= label-horizon-hours, default: 24).",
    )
    research_parser.add_argument(
        "--embargo-hours",
        type=int,
        default=48,
        help="Embargo isolation gap in hours (24..72, default: 48).",
    )
    research_parser.add_argument(
        "--holdout-months",
        type=int,
        default=6,
        help="Most recent calendar months locked as Sealed Holdout (default: 6).",
    )
    research_parser.add_argument(
        "--unlock-sealed-holdout",
        action="store_true",
        help="Explicitly unlock the Sealed Holdout for a single one-shot final verification run.",
    )
    research_parser.add_argument(
        "--holdout-registry",
        default=None,
        help="Optional path to the one-shot Sealed Holdout protocol ledger JSON file.",
    )
    research_parser.add_argument(
        "--start",
        default=None,
        help="Inclusive UTC start date (YYYY-MM-DD) or ISO-8601 Decision Bar boundary.",
    )
    research_parser.add_argument(
        "--end",
        default=None,
        help="Inclusive UTC end date (YYYY-MM-DD, end-of-day) or ISO-8601 Decision Bar boundary.",
    )
    research_parser.add_argument(
        "--initial-equity",
        type=float,
        default=10_000.0,
        help="Starting cross-margin USDT account equity (default: 10000.0).",
    )
    research_parser.add_argument(
        "--taker-fee-bps",
        type=float,
        default=5.0,
        help="Taker fee rate in basis points (default: 5.0).",
    )
    research_parser.add_argument(
        "--base-slippage-bps",
        type=float,
        default=1.0,
        help="Base dynamic slippage component in basis points (default: 1.0).",
    )
    research_parser.add_argument(
        "--cadence-hours",
        type=int,
        choices=(1, 4, 8),
        default=4,
        help="Primary Decision Bar rebalance cadence in hours (default: 4).",
    )
    research_parser.add_argument(
        "--max-gross-leverage",
        type=float,
        default=2.0,
        help="Risk Envelope Gross Leverage cap (default: 2.0).",
    )
    research_parser.add_argument(
        "--max-single-exposure",
        type=float,
        default=0.20,
        help="Risk Envelope single-contract exposure cap (default: 0.20).",
    )
    research_parser.add_argument(
        "--no-trade-band",
        type=float,
        default=0.02,
        help="Risk Envelope No-Trade Band deadband (default: 0.02).",
    )
    research_parser.add_argument(
        "--macro-offset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable the low-frequency macro Net Exposure offset (default: disabled).",
    )
    research_parser.add_argument(
        "--no-dynamic-universe",
        action="store_true",
        help=(
            "Evaluate directly on all contracts in the Parquet store "
            "without dynamic Universe warmup."
        ),
    )
    _add_universe_config_args(
        research_parser,
        frequency_flag="--universe-frequency",
        frequency_dest="universe_frequency",
    )
    research_parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Effective trial count N for Deflated Sharpe Ratio multiple-testing adjustment.",
    )
    research_parser.add_argument(
        "--discover",
        action="store_true",
        help=(
            "Enable deterministic evolutionary & systematic AST Factor discovery with "
            "train-window-only orthogonal admission inside each Purged Walk-Forward fold."
        ),
    )
    research_parser.add_argument(
        "--discovery-seed",
        type=int,
        default=42,
        help="Deterministic random seed for evolutionary Factor discovery (default: 42).",
    )
    research_parser.add_argument(
        "--discovery-backend",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help=(
            "Batch Factor evaluation backend for discovery: auto (CUDA if available, else CPU), "
            "cuda, or cpu (default: auto)."
        ),
    )
    research_parser.add_argument(
        "--discovery-population",
        type=int,
        default=48,
        help="Evolutionary GP population size per generation (default: 48).",
    )
    research_parser.add_argument(
        "--discovery-generations",
        type=int,
        default=5,
        help="Number of evolutionary GP generations per Purged Walk-Forward fold (default: 5).",
    )
    research_parser.add_argument(
        "--discovery-min-factors",
        type=int,
        default=8,
        help="Target minimum orthogonal admitted Factors per fold (default: 8).",
    )
    research_parser.add_argument(
        "--discovery-max-factors",
        type=int,
        default=20,
        help="Hard maximum orthogonal admitted Factors per fold (default: 20).",
    )
    research_parser.add_argument(
        "--discovery-max-corr",
        type=float,
        default=0.70,
        help="Greedy orthogonalization pairwise |Spearman rho| ceiling (default: 0.70).",
    )
    research_parser.add_argument(
        "--discovery-min-ic",
        type=float,
        default=0.005,
        help="Single-Factor admission minimum |mean Rank IC| on training data (default: 0.005).",
    )
    research_parser.add_argument(
        "--discovery-min-icir",
        type=float,
        default=0.05,
        help="Single-Factor admission minimum |ICIR| on training data (default: 0.05).",
    )
    research_parser.add_argument(
        "--discovery-min-consistency",
        type=float,
        default=0.60,
        help=(
            "Minimum cross-subperiod directional sign consistency ratio in [0, 1] (default: 0.60)."
        ),
    )
    research_parser.add_argument(
        "--discovery-max-turnover",
        type=float,
        default=1.50,
        help="Maximum single-Factor cross-sectional signal turnover gate (default: 1.50).",
    )
    research_parser.add_argument(
        "--discovery-complexity-penalty",
        type=float,
        default=0.02,
        help="Parsimony penalty per AST operator in evolutionary fitness (default: 0.02).",
    )
    research_parser.add_argument(
        "--no-discovery-seeds",
        action="store_true",
        help="Exclude curated seed Factors from the joint orthogonal discovery admission pool.",
    )
    research_parser.add_argument(
        "--strict-discovery-gate",
        action="store_true",
        help=(
            "Disable controlled minimum-pool backfill and admit only Factors that pass every "
            "single-Factor admission gate strictly."
        ),
    )
    research_parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory to export the offline artifact package (report.md, metrics.json, "
            "Parquet curves, locked_portfolio.json). Defaults to an isolated folder under "
            "artifacts/research/."
        ),
    )
    research_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured research metrics, baselines, DSR, and stress tests as JSON.",
    )
    backtest_parser = subparsers.add_parser(
        "backtest",
        help="Run standalone compounding BacktestBroker historical replay for a Factor Portfolio.",
    )
    backtest_parser.add_argument(
        "--store",
        default="data/usdm",
        help="Root directory of the partitioned Parquet market store (default: data/usdm).",
    )
    backtest_parser.add_argument(
        "--portfolio-config",
        default=None,
        help="Path to a locked Factor Portfolio JSON configuration file.",
    )
    backtest_parser.add_argument(
        "--seed-factors",
        default=None,
        help=(
            "Comma-separated curated seed Factor names for an equal-weight Factor Portfolio "
            "(used when --portfolio-config is omitted)."
        ),
    )
    backtest_parser.add_argument(
        "--start",
        default=None,
        help="Inclusive UTC start date (YYYY-MM-DD) or ISO-8601 Decision Bar boundary.",
    )
    backtest_parser.add_argument(
        "--end",
        default=None,
        help="Inclusive UTC end date (YYYY-MM-DD, end-of-day) or ISO-8601 Decision Bar boundary.",
    )
    backtest_parser.add_argument(
        "--initial-equity",
        type=float,
        default=10_000.0,
        help="Starting cross-margin USDT account equity (default: 10000.0).",
    )
    backtest_parser.add_argument(
        "--taker-fee-bps",
        type=float,
        default=5.0,
        help="Taker fee rate in basis points (default: 5.0).",
    )
    backtest_parser.add_argument(
        "--base-slippage-bps",
        type=float,
        default=1.0,
        help="Base dynamic slippage component in basis points (default: 1.0).",
    )
    backtest_parser.add_argument(
        "--max-gross-leverage",
        type=float,
        default=None,
        help="Optional Risk Envelope Gross Leverage cap override.",
    )
    backtest_parser.add_argument(
        "--max-single-exposure",
        type=float,
        default=None,
        help="Optional Risk Envelope single-contract exposure cap override.",
    )
    backtest_parser.add_argument(
        "--no-trade-band",
        type=float,
        default=None,
        help="Optional Risk Envelope No-Trade Band override.",
    )
    backtest_parser.add_argument(
        "--cadence-hours",
        type=int,
        choices=(1, 4, 8),
        default=None,
        help="Optional rebalance Decision Bar cadence in hours (1, 4, or 8).",
    )
    backtest_parser.add_argument(
        "--macro-offset",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the low-frequency macro Net Exposure offset.",
    )
    backtest_parser.add_argument(
        "--no-dynamic-universe",
        action="store_true",
        help=(
            "Replay directly on all contracts in the Parquet store without dynamic Universe warmup."
        ),
    )
    _add_universe_config_args(
        backtest_parser,
        frequency_flag="--universe-frequency",
        frequency_dest="universe_frequency",
    )
    backtest_parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional directory to export replay metrics, Markdown report, "
            "equity curve, and attribution."
        ),
    )
    backtest_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit historical replay metrics and reconciliation summary as JSON.",
    )

    trade_parser = subparsers.add_parser(
        "trade",
        help="Run the unified Broker in Dry-Run Mode, Canary Mode, or Live Mode.",
    )
    trade_parser.add_argument(
        "--mode",
        choices=("dry-run", "canary", "live"),
        default=None,
        help="Execution mode (default: ALPHAGPT_MODE env var or dry-run).",
    )
    trade_parser.add_argument(
        "--portfolio-config",
        default=None,
        help=(
            "Path to a locked Factor Portfolio JSON configuration file "
            "(fallback: ALPHAGPT_PORTFOLIO_CONFIG or an existing SQLite audit ledger)."
        ),
    )
    trade_parser.add_argument(
        "--seed-factors",
        default=None,
        help=(
            "Comma-separated curated seed Factor names for an equal-weight Factor Portfolio "
            "(fallback: ALPHAGPT_SEED_FACTORS when --portfolio-config is omitted)."
        ),
    )
    trade_parser.add_argument(
        "--ledger",
        default=None,
        help=(
            "Path to the local SQLite audit ledger "
            "(default: ALPHAGPT_LEDGER_PATH or .runtime/dry_run.sqlite)."
        ),
    )
    trade_parser.add_argument(
        "--store",
        default=None,
        help=(
            "Optional local Parquet market store directory used to accelerate history warmup "
            "(fallback: ALPHAGPT_STORE_DIR)."
        ),
    )
    trade_parser.add_argument(
        "--symbols",
        default=None,
        help=(
            "Optional comma-separated USD-M perpetual contracts to observe "
            "(fallback: ALPHAGPT_SYMBOLS; omit to discover active USD-M perpetuals)."
        ),
    )
    trade_parser.add_argument(
        "--initial-equity",
        type=float,
        default=None,
        help=(
            "Initial simulated cross-margin USDT equity for a new ledger "
            "(default: ALPHAGPT_INITIAL_EQUITY or 10000.0)."
        ),
    )
    trade_parser.add_argument(
        "--taker-fee-bps",
        type=float,
        default=5.0,
        help="Taker fee rate in basis points (default: 5.0).",
    )
    trade_parser.add_argument(
        "--base-slippage-bps",
        type=float,
        default=1.0,
        help="Base dynamic slippage component in basis points (default: 1.0).",
    )
    trade_parser.add_argument(
        "--no-bbo-fills",
        action="store_true",
        help="Disable live BBO ask/bid crossing and fill from closed bar price + slippage.",
    )
    trade_parser.add_argument(
        "--max-gross-leverage",
        type=float,
        default=None,
        help="Optional Risk Envelope Gross Leverage cap override.",
    )
    trade_parser.add_argument(
        "--max-single-exposure",
        type=float,
        default=None,
        help="Optional Risk Envelope single-contract exposure cap override.",
    )
    trade_parser.add_argument(
        "--no-trade-band",
        type=float,
        default=None,
        help="Optional Risk Envelope No-Trade Band override.",
    )
    trade_parser.add_argument(
        "--cadence-hours",
        type=int,
        choices=(1, 4, 8),
        default=None,
        help="Optional rebalance Decision Bar cadence in hours (1, 4, or 8).",
    )
    trade_parser.add_argument(
        "--macro-offset",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the low-frequency macro Net Exposure offset.",
    )
    trade_parser.add_argument(
        "--rest-base-url",
        default=None,
        help="Base URL for Binance USD-M public REST endpoints (fallback: ALPHAGPT_REST_BASE_URL).",
    )
    trade_parser.add_argument(
        "--stream-mode",
        choices=("rest", "ws"),
        default=None,
        help=(
            "Public market stream transport mode: rest or ws "
            "(default: ALPHAGPT_STREAM_MODE or rest)."
        ),
    )
    trade_parser.add_argument(
        "--ws-base-url",
        default=None,
        help=(
            "Base URL for Binance USD-M WebSocket streams when --stream-mode=ws "
            f"(default: ALPHAGPT_WS_BASE_URL or {DEFAULT_WS_BASE_URL})."
        ),
    )
    trade_parser.add_argument(
        "--no-dynamic-universe",
        action="store_true",
        help="Disable causal dynamic Universe rank/age filtering during online trading.",
    )
    _add_universe_config_args(
        trade_parser,
        frequency_flag="--universe-frequency",
        frequency_dest="universe_frequency",
    )
    trade_parser.add_argument(
        "--warmup-bars",
        type=int,
        default=None,
        help=(
            "Number of historical closed 1-hour bars to warm up Factors "
            "(default: ALPHAGPT_WARMUP_BARS or 168)."
        ),
    )
    trade_parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=None,
        help=(
            "Polling interval in seconds between public market checks "
            "(default: ALPHAGPT_POLL_INTERVAL_SECONDS or 5.0)."
        ),
    )
    trade_parser.add_argument(
        "--max-bars",
        type=int,
        default=None,
        help="Optional maximum number of new Decision Bars to process before exiting.",
    )
    trade_parser.add_argument(
        "--once",
        action="store_true",
        help="Process available closed Decision Bar(s) once and exit cleanly.",
    )
    trade_parser.add_argument(
        "--stale-feed-threshold-ms",
        type=int,
        default=None,
        help=(
            "Kill-Switch stale market data threshold in milliseconds "
            "(default: ALPHAGPT_STALE_FEED_THRESHOLD_MS or 60000)."
        ),
    )
    trade_parser.add_argument(
        "--max-order-failures",
        type=int,
        default=None,
        help=(
            "Kill-Switch consecutive order failure limit "
            "(default: ALPHAGPT_MAX_ORDER_FAILURES or 3)."
        ),
    )
    trade_parser.add_argument(
        "--max-reconciliation-mismatches",
        type=int,
        default=None,
        help=(
            "Kill-Switch consecutive exchange reconciliation mismatch limit "
            "(default: ALPHAGPT_MAX_RECONCILIATION_MISMATCHES or 1)."
        ),
    )
    trade_parser.add_argument(
        "--max-bbo-mark-deviation",
        type=float,
        default=None,
        help=(
            "Live/Canary BBO vs mark price slippage guard fraction "
            "(default: ALPHAGPT_MAX_BBO_MARK_DEVIATION or 0.005)."
        ),
    )
    trade_parser.add_argument(
        "--symbol-leverage-cap",
        type=int,
        default=None,
        help=(
            "Per-contract leverage cap configured during ADR-0005 startup preflight "
            "(default: ALPHAGPT_SYMBOL_LEVERAGE_CAP or 3)."
        ),
    )
    trade_parser.add_argument(
        "--canary-max-order-notional",
        type=float,
        default=None,
        help=(
            "Canary Mode hard per-order notional cap in USDT "
            "(default: ALPHAGPT_CANARY_MAX_ORDER_NOTIONAL or 50.0)."
        ),
    )
    trade_parser.add_argument(
        "--canary-max-total-notional",
        type=float,
        default=None,
        help=(
            "Canary Mode hard total gross notional cap in USDT "
            "(default: ALPHAGPT_CANARY_MAX_TOTAL_NOTIONAL or 200.0)."
        ),
    )
    trade_parser.add_argument(
        "--flatten-on-kill-switch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Execute force_flatten on open positions when Kill-Switch triggers "
            "(default: ALPHAGPT_FLATTEN_ON_KILL_SWITCH or true)."
        ),
    )
    trade_parser.add_argument(
        "--ack-kill-switch",
        default=None,
        help=(
            "Explicit operator acknowledgment note to clear an active Kill-Switch latch "
            "before resuming trading."
        ),
    )
    trade_parser.add_argument(
        "--rebaseline-peak-equity",
        action="store_true",
        help=(
            "When used with --ack-kill-switch, reset persisted peak equity to current equity "
            "after operator review of a hard drawdown event."
        ),
    )
    trade_parser.add_argument(
        "--webhook-provider",
        choices=WEBHOOK_PROVIDERS,
        default=None,
        help=(
            "Optional HTTP Webhook provider (telegram, feishu, dingtalk, discord, generic; "
            "fallback: ALPHAGPT_WEBHOOK_PROVIDER)."
        ),
    )
    trade_parser.add_argument(
        "--webhook-url",
        default=None,
        help="Optional HTTP Webhook target URL (fallback: ALPHAGPT_WEBHOOK_URL).",
    )
    trade_parser.add_argument(
        "--webhook-chat-id",
        default=None,
        help=(
            "Telegram chat_id when --webhook-provider=telegram "
            "(fallback: ALPHAGPT_WEBHOOK_CHAT_ID)."
        ),
    )
    trade_parser.add_argument(
        "--log-json",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Emit structured UTC JSON operational logs to stderr "
            "(default: ALPHAGPT_LOG_JSON or false)."
        ),
    )
    trade_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the trading session summary as JSON.",
    )

    status_parser = subparsers.add_parser(
        "status",
        help="Inspect runtime equity, open positions, Funding Settlement ledger, and attribution.",
    )
    status_parser.add_argument(
        "--ledger",
        default=None,
        help=(
            "Path to the local SQLite audit ledger "
            "(default: ALPHAGPT_LEDGER_PATH or .runtime/dry_run.sqlite)."
        ),
    )
    status_parser.add_argument(
        "--recent-fills",
        type=int,
        default=10,
        help="Maximum number of recent rebalance fills to display (default: 10).",
    )
    status_parser.add_argument(
        "--ack-kill-switch",
        default=None,
        help=(
            "Explicit operator acknowledgment note to clear an active Kill-Switch latch "
            "in the SQLite audit ledger."
        ),
    )
    status_parser.add_argument(
        "--rebaseline-peak-equity",
        action="store_true",
        help=(
            "When used with --ack-kill-switch, reset persisted peak equity to current equity "
            "after operator review of a hard drawdown event."
        ),
    )
    status_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit runtime status as JSON.",
    )

    return parser


def _collect_health(context: RuntimeContext) -> HealthStatus:
    timestamp_utc = context.clock.now_utc().isoformat().replace("+00:00", "Z")
    return HealthStatus(
        status="ok",
        version=__version__,
        python=platform.python_version(),
        runtime_mode="pure-cpu",
        research_extra_available=research_dependencies_available(),
        timestamp_utc=timestamp_utc,
        commands=COMMAND_NAMES,
    )


def _handle_health(context: RuntimeContext, *, as_json: bool, out: TextIO) -> int:
    health = _collect_health(context)
    if as_json:
        out.write(json.dumps(asdict(health), indent=2) + "\n")
    else:
        research_state = "available" if health.research_extra_available else "not installed"
        out.write(
            f"alphagpt-binance {health.version} | status={health.status} | "
            f"runtime={health.runtime_mode} | python={health.python} | "
            f"research-extra={research_state} | utc={health.timestamp_utc}\n"
        )
    return 0


def _handle_data_sync(
    args: argparse.Namespace,
    *,
    context: RuntimeContext,
    out: TextIO,
    err: TextIO,
) -> int:
    now_utc = context.clock.now_utc()
    try:
        start_utc = (
            _parse_cli_utc_bound(str(args.start), is_end=False, clamp_to_now_utc=now_utc)
            if args.start is not None
            else None
        )
        end_utc = (
            _parse_cli_utc_bound(str(args.end), is_end=True, clamp_to_now_utc=now_utc)
            if args.end is not None
            else None
        )
        symbols = _parse_symbols_arg(args.symbols)
        config = DataSyncConfig(
            store_dir=Path(str(args.store)),
            start_utc=start_utc,
            end_utc=end_utc,
            symbols=symbols,
            endpoints=DataEndpoints(
                vision_base_url=str(args.vision_base_url),
                vision_s3_url=str(args.vision_s3_url),
                rest_base_url=str(args.rest_base_url),
            ),
            force=bool(args.force),
        )
        report = sync_usdm_data(config, http=context.http, clock=context.clock)
    except (DataError, HttpTransportError, ValueError) as exc:
        err.write(f"Data sync failed: {exc}\n")
        return 1

    if args.as_json:
        out.write(json.dumps(asdict(report), indent=2) + "\n")
    else:
        total_bars = sum(item.bars_written for item in report.symbol_reports)
        out.write(
            f"Synced {len(report.synced_symbols)}/{len(report.discovered_symbols)} contracts "
            f"({total_bars} 1h bars, {report.contract_metadata_count} contract specs, "
            f"{report.margin_bracket_count} margin brackets) into {report.store_dir} "
            f"[{report.start_utc} .. {report.end_utc}]\n"
        )
    return 0


def _handle_data_universe(
    args: argparse.Namespace,
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    try:
        start_utc = (
            _parse_cli_utc_bound(str(args.start), is_end=False) if args.start is not None else None
        )
        end_utc = _parse_cli_utc_bound(str(args.end), is_end=True) if args.end is not None else None
        config = _universe_config_from_args(args, frequency_attr="frequency")
        store = ParquetMarketStore(Path(str(args.store)))
        result = build_dynamic_universe(store, config, start_utc=start_utc, end_utc=end_utc)
        exported_paths: dict[str, Path] | None = None
        if args.export_dir is not None:
            exported_paths = result.export(Path(str(args.export_dir)))
    except (DataError, OSError, ValueError) as exc:
        err.write(f"Universe query failed: {exc}\n")
        return 1

    if args.as_json:
        payload = result.to_report_dict()
        if exported_paths is not None:
            payload["exported_files"] = {k: str(v) for k, v in exported_paths.items()}
        out.write(json.dumps(payload, indent=2) + "\n")
        return 0

    out.write(result.format_text_report())
    if exported_paths is not None:
        out.write(f"Exported Universe outputs to {args.export_dir}\n")
    return 0


def _build_portfolio_config_from_cli(args: argparse.Namespace) -> FactorPortfolioConfig:
    if args.portfolio_config is not None and args.seed_factors is not None:
        raise ValueError("Specify either --portfolio-config or --seed-factors, not both")

    if args.portfolio_config is not None:
        base_cfg = load_portfolio_config(Path(str(args.portfolio_config)))
    elif args.seed_factors is not None:
        names = tuple(part.strip() for part in str(args.seed_factors).split(",") if part.strip())
        if not names:
            raise ValueError("--seed-factors must contain at least one seed Factor name")
        weight = 1.0 / len(names)
        factors = tuple(FactorWeight(factor=get_seed_factor(name), weight=weight) for name in names)
        base_cfg = FactorPortfolioConfig(
            name=f"seed_equal_weight({','.join(names)})",
            factors=factors,
        )
    else:
        raise ValueError("backtest requires either --portfolio-config or --seed-factors")

    risk = base_cfg.risk_envelope
    macro = (
        replace(risk.macro_offset, enabled=bool(args.macro_offset))
        if args.macro_offset is not None
        else risk.macro_offset
    )
    max_gross = (
        float(args.max_gross_leverage)
        if args.max_gross_leverage is not None
        else risk.max_gross_leverage
    )
    updated_risk = replace(
        risk,
        base_gross_leverage=min(risk.base_gross_leverage, max_gross),
        max_gross_leverage=max_gross,
        max_single_exposure=(
            float(args.max_single_exposure)
            if args.max_single_exposure is not None
            else risk.max_single_exposure
        ),
        no_trade_band=(
            float(args.no_trade_band) if args.no_trade_band is not None else risk.no_trade_band
        ),
        macro_offset=macro,
    )
    return replace(
        base_cfg,
        risk_envelope=updated_risk,
        rebalance_cadence_hours=(
            int(args.cadence_hours)
            if args.cadence_hours is not None
            else base_cfg.rebalance_cadence_hours
        ),
    )


def _handle_backtest(
    args: argparse.Namespace,
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    try:
        portfolio_cfg = _build_portfolio_config_from_cli(args)
        start_utc = (
            _parse_cli_utc_bound(str(args.start), is_end=False) if args.start is not None else None
        )
        end_utc = _parse_cli_utc_bound(str(args.end), is_end=True) if args.end is not None else None
        universe_cfg = _universe_config_from_args(args, frequency_attr="universe_frequency")
        cost_model = CostModelConfig(
            taker_fee_rate=float(args.taker_fee_bps) * 1e-4,
            base_slippage_bps=float(args.base_slippage_bps),
        )
        bt_cfg = BacktestConfig(
            initial_equity=float(args.initial_equity),
            cost_model=cost_model,
            universe_config=universe_cfg,
            use_dynamic_universe=not bool(args.no_dynamic_universe),
            start_utc=start_utc,
            end_utc=end_utc,
        )
        store = ParquetMarketStore(Path(str(args.store)))
        result = run_backtest(store, portfolio_cfg, bt_cfg)
        exported_paths: dict[str, Path] | None = None
        if args.output_dir is not None:
            exported_paths = result.export(Path(str(args.output_dir)))
    except (
        DataError,
        ExecutionError,
        FactorError,
        KeyError,
        OSError,
        PortfolioError,
        ValueError,
    ) as exc:
        err.write(f"BacktestBroker historical replay failed: {exc}\n")
        return 1

    if args.as_json:
        payload = result.to_report_dict()
        if exported_paths is not None:
            payload["exported_files"] = {k: str(v) for k, v in exported_paths.items()}
        out.write(json.dumps(payload, indent=2) + "\n")
        return 0

    out.write(result.format_text_report())
    if exported_paths is not None:
        out.write(f"Exported BacktestBroker replay outputs to {args.output_dir}\n")
    return 0


def _handle_research(
    args: argparse.Namespace,
    *,
    context: RuntimeContext,
    out: TextIO,
    err: TextIO,
) -> int:
    try:
        factor_specs: tuple[FactorSpec, ...]
        if args.seed_factors is not None:
            names = tuple(
                part.strip() for part in str(args.seed_factors).split(",") if part.strip()
            )
            if not names:
                raise ValueError("--seed-factors must contain at least one seed Factor name")
            factor_specs = tuple(get_seed_factor(name) for name in names)
        else:
            factor_specs = get_seed_factors()

        start_utc = (
            _parse_cli_utc_bound(str(args.start), is_end=False) if args.start is not None else None
        )
        end_utc = _parse_cli_utc_bound(str(args.end), is_end=True) if args.end is not None else None
        universe_cfg = _universe_config_from_args(args, frequency_attr="universe_frequency")
        max_gross = float(args.max_gross_leverage)
        risk_cfg = RiskEnvelopeConfig(
            base_gross_leverage=min(1.0, max_gross),
            max_gross_leverage=max_gross,
            max_single_exposure=float(args.max_single_exposure),
            no_trade_band=float(args.no_trade_band),
            macro_offset=MacroOffsetConfig(enabled=bool(args.macro_offset)),
        )
        cost_model = CostModelConfig(
            taker_fee_rate=float(args.taker_fee_bps) * 1e-4,
            base_slippage_bps=float(args.base_slippage_bps),
        )
        wf_cfg = WalkForwardConfig(
            train_window_months=int(args.train_months),
            test_window_months=int(args.test_months),
            window_mode=args.window_mode,
            purge_hours=int(args.purge_hours),
            embargo_hours=int(args.embargo_hours),
        )
        combiner_cfg = CombinerConfig(
            method=args.combiner,
            label_horizon_hours=int(args.label_horizon_hours),
            l2_alpha=float(args.l2_alpha),
            l1_ratio=float(args.l1_ratio),
            turnover_penalty=float(args.turnover_penalty),
            factor_turnover_penalty=float(args.factor_turnover_penalty),
        )
        holdout_cfg = SealedHoldoutPolicy(
            holdout_months=int(args.holdout_months),
            allow_final_unlock=bool(args.unlock_sealed_holdout),
            registry_path=(
                Path(str(args.holdout_registry)) if args.holdout_registry is not None else None
            ),
        )
        discovery_cfg: FactorDiscoveryConfig | None = None
        if bool(args.discover):
            admission_cfg = FactorAdmissionConfig(
                min_abs_rank_ic=float(args.discovery_min_ic),
                min_abs_icir=float(args.discovery_min_icir),
                min_subperiod_sign_consistency=float(args.discovery_min_consistency),
                max_factor_turnover=float(args.discovery_max_turnover),
                max_pairwise_spearman=float(args.discovery_max_corr),
                min_admitted_factors=int(args.discovery_min_factors),
                max_admitted_factors=int(args.discovery_max_factors),
                relax_gate_if_below_min=not bool(args.strict_discovery_gate),
            )
            discovery_cfg = FactorDiscoveryConfig(
                seed=int(args.discovery_seed),
                backend=args.discovery_backend,
                population_size=int(args.discovery_population),
                generations=int(args.discovery_generations),
                complexity_penalty=float(args.discovery_complexity_penalty),
                include_seed_pool=not bool(args.no_discovery_seeds),
                admission=admission_cfg,
            )
        research_cfg = ResearchConfig(
            walk_forward=wf_cfg,
            combiner=combiner_cfg,
            holdout=holdout_cfg,
            risk_envelope=risk_cfg,
            cost_model=cost_model,
            universe_config=universe_cfg,
            initial_equity=float(args.initial_equity),
            rebalance_cadence_hours=int(args.cadence_hours),
            use_dynamic_universe=not bool(args.no_dynamic_universe),
            trial_count=int(args.n_trials) if args.n_trials is not None else None,
            start_utc=start_utc,
            end_utc=end_utc,
            discovery=discovery_cfg,
        )
        store = ParquetMarketStore(Path(str(args.store)))
        result = run_research(
            store,
            research_cfg,
            factor_specs=factor_specs,
            clock=context.clock,
        )
        if args.output_dir is not None:
            resolved_out_dir = Path(str(args.output_dir))
        else:
            ts_slug = context.clock.now_utc().strftime("%Y%m%dT%H%M%SZ")
            short_hash = result.protocol.protocol_hash[:8]
            resolved_out_dir = (
                Path("artifacts")
                / "research"
                / f"{ts_slug}_{research_cfg.combiner.method}_{short_hash}"
            )
        exported_paths = result.export(resolved_out_dir)
    except (
        DataError,
        ExecutionError,
        FactorError,
        KeyError,
        OSError,
        PortfolioError,
        ResearchError,
        RuntimeError,
        ValueError,
    ) as exc:
        err.write(f"Research run failed: {exc}\n")
        return 1

    if args.as_json:
        payload = result.to_report_dict()
        payload["output_dir"] = str(resolved_out_dir)
        payload["exported_files"] = {k: str(v) for k, v in exported_paths.items()}
        out.write(json.dumps(payload, indent=2) + "\n")
        return 0

    out.write(result.format_text_report())
    out.write(f"Exported offline research artifact package to {resolved_out_dir}\n")
    return 0


def _env_str(environ: Mapping[str, str], name: str) -> str | None:
    raw = environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _env_bool(environ: Mapping[str, str], name: str, *, default: bool) -> bool:
    raw = _env_str(environ, name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _env_int(environ: Mapping[str, str], name: str, *, default: int) -> int:
    raw = _env_str(environ, name)
    if raw is None:
        return default
    return int(raw)


def _env_float(environ: Mapping[str, str], name: str, *, default: float) -> float:
    raw = _env_str(environ, name)
    if raw is None:
        return default
    return float(raw)


def _resolve_trade_portfolio_config(
    args: argparse.Namespace,
    *,
    mode: str,
    ledger_path: Path,
    environ: Mapping[str, str],
) -> FactorPortfolioConfig:
    resolved_portfolio = (
        args.portfolio_config
        if args.portfolio_config is not None
        else _env_str(environ, "ALPHAGPT_PORTFOLIO_CONFIG")
    )
    resolved_seeds = (
        args.seed_factors
        if args.seed_factors is not None
        else _env_str(environ, "ALPHAGPT_SEED_FACTORS")
    )
    if resolved_portfolio is not None or resolved_seeds is not None:
        patched = argparse.Namespace(**vars(args))
        patched.portfolio_config = resolved_portfolio
        patched.seed_factors = resolved_seeds
        return _build_portfolio_config_from_cli(patched)
    if ledger_path.is_file():
        with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
            state = ledger.load_state()
        if state is not None:
            return state.load_portfolio_config()
    raise ValueError(
        f"trade --mode {mode} requires --portfolio-config or --seed-factors "
        "(or an existing initialized --ledger)"
    )


def _resolve_webhook_config(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str],
) -> WebhookConfig | None:
    provider_raw = (
        args.webhook_provider
        if args.webhook_provider is not None
        else _env_str(environ, "ALPHAGPT_WEBHOOK_PROVIDER")
    )
    url_raw = (
        args.webhook_url
        if args.webhook_url is not None
        else _env_str(environ, "ALPHAGPT_WEBHOOK_URL")
    )
    chat_id_raw = (
        args.webhook_chat_id
        if args.webhook_chat_id is not None
        else _env_str(environ, "ALPHAGPT_WEBHOOK_CHAT_ID")
    )
    if provider_raw is None and url_raw is None:
        return None
    if url_raw is None:
        raise ValueError("--webhook-url (or ALPHAGPT_WEBHOOK_URL) is required when webhook is set")
    provider_str = (provider_raw or "generic").strip().lower()
    if provider_str not in WEBHOOK_PROVIDERS:
        raise ValueError(
            f"Unsupported webhook provider {provider_str!r}; expected one of {WEBHOOK_PROVIDERS}"
        )
    return WebhookConfig(
        provider=cast(WebhookProvider, provider_str),
        url=url_raw,
        chat_id=chat_id_raw,
    )


def _handle_trade(
    args: argparse.Namespace,
    *,
    context: RuntimeContext,
    out: TextIO,
    err: TextIO,
) -> int:
    env = context.environ
    mode_raw = args.mode if args.mode is not None else (_env_str(env, "ALPHAGPT_MODE") or "dry-run")
    mode = str(mode_raw).strip().lower()
    if mode not in {"dry-run", "canary", "live"}:
        err.write(
            f"Invalid execution mode {mode!r}; expected one of ('dry-run', 'canary', 'live').\n"
        )
        return 1

    mode_labels = {"dry-run": "Dry-Run Mode", "canary": "Canary Mode", "live": "Live Mode"}
    default_ledgers = {
        "dry-run": ".runtime/dry_run.sqlite",
        "canary": ".runtime/canary.sqlite",
        "live": ".runtime/live.sqlite",
    }

    try:
        ledger_raw = (
            args.ledger
            if args.ledger is not None
            else (_env_str(env, "ALPHAGPT_LEDGER_PATH") or default_ledgers[mode])
        )
        ledger_path = Path(str(ledger_raw))
        portfolio_cfg = _resolve_trade_portfolio_config(
            args, mode=mode, ledger_path=ledger_path, environ=env
        )
        symbols_raw = (
            args.symbols if args.symbols is not None else _env_str(env, "ALPHAGPT_SYMBOLS")
        )
        symbols = _parse_symbols_arg(symbols_raw)
        store_raw = args.store if args.store is not None else _env_str(env, "ALPHAGPT_STORE_DIR")
        rest_base_url = (
            str(args.rest_base_url)
            if args.rest_base_url is not None
            else (_env_str(env, "ALPHAGPT_REST_BASE_URL") or DEFAULT_REST_BASE_URL)
        )
        stream_mode_raw = (
            str(args.stream_mode)
            if args.stream_mode is not None
            else (_env_str(env, "ALPHAGPT_STREAM_MODE") or "rest")
        )
        stream_mode = stream_mode_raw.strip().lower()
        if stream_mode not in {"rest", "ws"}:
            raise ValueError(f"Invalid --stream-mode {stream_mode!r}; expected 'rest' or 'ws'")
        ws_base_url = (
            str(args.ws_base_url)
            if args.ws_base_url is not None
            else (_env_str(env, "ALPHAGPT_WS_BASE_URL") or DEFAULT_WS_BASE_URL)
        )
        universe_cfg = _universe_config_from_args(args, frequency_attr="universe_frequency")
        use_dynamic_universe: bool | None = (
            False if bool(args.no_dynamic_universe) else (None if symbols is not None else True)
        )
        resolved_market_stream: MarketStream | None = context.market_stream
        if resolved_market_stream is None and stream_mode == "ws":
            resolved_market_stream = WebSocketMarketStream(base_url=ws_base_url)
        resolved_user_stream: UserDataStream | None = context.user_stream
        if resolved_user_stream is None and stream_mode == "ws" and mode != "dry-run":
            resolved_user_stream = WebSocketUserDataStream(base_url=ws_base_url)
        warmup_bars = (
            int(args.warmup_bars)
            if args.warmup_bars is not None
            else _env_int(env, "ALPHAGPT_WARMUP_BARS", default=168)
        )
        poll_interval = (
            float(args.poll_interval_seconds)
            if args.poll_interval_seconds is not None
            else _env_float(env, "ALPHAGPT_POLL_INTERVAL_SECONDS", default=5.0)
        )
        stale_threshold_ms = (
            int(args.stale_feed_threshold_ms)
            if args.stale_feed_threshold_ms is not None
            else _env_int(env, "ALPHAGPT_STALE_FEED_THRESHOLD_MS", default=60_000)
        )
        max_order_failures = (
            int(args.max_order_failures)
            if args.max_order_failures is not None
            else _env_int(env, "ALPHAGPT_MAX_ORDER_FAILURES", default=3)
        )
        max_recon_mismatches = (
            int(args.max_reconciliation_mismatches)
            if args.max_reconciliation_mismatches is not None
            else _env_int(env, "ALPHAGPT_MAX_RECONCILIATION_MISMATCHES", default=1)
        )
        flatten_on_ks = (
            bool(args.flatten_on_kill_switch)
            if args.flatten_on_kill_switch is not None
            else _env_bool(env, "ALPHAGPT_FLATTEN_ON_KILL_SWITCH", default=True)
        )
        log_json = (
            bool(args.log_json)
            if args.log_json is not None
            else _env_bool(env, "ALPHAGPT_LOG_JSON", default=False)
        )
        webhook_cfg = _resolve_webhook_config(args, environ=env)
        kill_switch_cfg = KillSwitchConfig(
            stale_feed_threshold_ms=stale_threshold_ms,
            max_consecutive_order_failures=max_order_failures,
            max_consecutive_reconciliation_mismatches=max_recon_mismatches,
            flatten_on_kill_switch=flatten_on_ks,
        )
        ack_note = str(args.ack_kill_switch) if args.ack_kill_switch is not None else None
        max_bars = int(args.max_bars) if args.max_bars is not None else None
        store_dir = Path(str(store_raw)) if store_raw is not None else None

        if mode == "dry-run":
            initial_equity = (
                float(args.initial_equity)
                if args.initial_equity is not None
                else _env_float(env, "ALPHAGPT_INITIAL_EQUITY", default=10_000.0)
            )
            cost_model = CostModelConfig(
                taker_fee_rate=float(args.taker_fee_bps) * 1e-4,
                base_slippage_bps=float(args.base_slippage_bps),
            )
            dry_cfg = DryRunConfig(
                ledger_path=ledger_path,
                initial_equity=initial_equity,
                cost_model=cost_model,
                use_bbo_fills=not bool(args.no_bbo_fills),
                symbols=symbols,
                store_dir=store_dir,
                endpoints=DataEndpoints(rest_base_url=rest_base_url),
                warmup_bars=warmup_bars,
                poll_interval_seconds=poll_interval,
                max_bars=max_bars,
                once=bool(args.once),
                kill_switch=kill_switch_cfg,
                webhook=webhook_cfg,
                acknowledge_kill_switch_note=ack_note,
                rebaseline_peak_equity=bool(args.rebaseline_peak_equity),
                use_dynamic_universe=use_dynamic_universe,
                universe_config=universe_cfg,
            )
            dry_result = run_dry_run(
                portfolio_cfg,
                dry_cfg,
                http=context.http,
                clock=context.clock,
                market_stream=resolved_market_stream,
                log_stream=err if log_json else None,
                install_signal_handlers=True,
            )
            if args.as_json:
                out.write(json.dumps(dry_result.to_dict(), indent=2) + "\n")
            else:
                out.write(dry_result.format_text_report())
            return 0

        live_mode = cast(LiveMode, mode)
        max_bbo_dev = (
            float(args.max_bbo_mark_deviation)
            if args.max_bbo_mark_deviation is not None
            else _env_float(env, "ALPHAGPT_MAX_BBO_MARK_DEVIATION", default=0.005)
        )
        symbol_lev_cap = (
            int(args.symbol_leverage_cap)
            if args.symbol_leverage_cap is not None
            else _env_int(env, "ALPHAGPT_SYMBOL_LEVERAGE_CAP", default=3)
        )
        canary_order_cap = (
            float(args.canary_max_order_notional)
            if args.canary_max_order_notional is not None
            else _env_float(env, "ALPHAGPT_CANARY_MAX_ORDER_NOTIONAL", default=50.0)
        )
        canary_total_cap = (
            float(args.canary_max_total_notional)
            if args.canary_max_total_notional is not None
            else _env_float(env, "ALPHAGPT_CANARY_MAX_TOTAL_NOTIONAL", default=200.0)
        )
        live_cfg = LiveRunConfig(
            mode=live_mode,
            ledger_path=ledger_path,
            symbols=symbols,
            store_dir=store_dir,
            endpoints=DataEndpoints(rest_base_url=rest_base_url),
            warmup_bars=warmup_bars,
            poll_interval_seconds=poll_interval,
            max_bars=max_bars,
            once=bool(args.once),
            broker=LiveBrokerConfig(
                mode=live_mode,
                max_bbo_mark_deviation=max_bbo_dev,
                symbol_leverage_cap=symbol_lev_cap,
                canary_max_order_notional=canary_order_cap,
                canary_max_total_notional=canary_total_cap,
            ),
            kill_switch=kill_switch_cfg,
            webhook=webhook_cfg,
            acknowledge_kill_switch_note=ack_note,
            rebaseline_peak_equity=bool(args.rebaseline_peak_equity),
            use_dynamic_universe=use_dynamic_universe,
            universe_config=universe_cfg,
        )
        live_result = run_live_trading(
            portfolio_cfg,
            live_cfg,
            http=context.http,
            clock=context.clock,
            environ=env,
            market_stream=resolved_market_stream,
            user_stream=resolved_user_stream,
            log_stream=err if log_json else None,
            install_signal_handlers=True,
        )
    except (
        DataError,
        ExecutionError,
        FactorError,
        HttpTransportError,
        KeyError,
        MarketStreamError,
        OSError,
        PortfolioError,
        ValueError,
    ) as exc:
        err.write(f"{mode_labels[mode]} failed: {exc}\n")
        return 1

    if args.as_json:
        out.write(json.dumps(live_result.to_dict(), indent=2) + "\n")
    else:
        out.write(live_result.format_text_report())
    return 0


def _handle_status(
    args: argparse.Namespace,
    *,
    context: RuntimeContext,
    out: TextIO,
    err: TextIO,
) -> int:
    try:
        ledger_raw = (
            args.ledger
            if args.ledger is not None
            else (_env_str(context.environ, "ALPHAGPT_LEDGER_PATH") or ".runtime/dry_run.sqlite")
        )
        ledger_path = Path(str(ledger_raw))
        if args.ack_kill_switch is not None:
            if not ledger_path.is_file():
                raise ExecutionError(f"SQLite audit ledger does not exist: {ledger_path}")
            with SQLiteAuditLedger(ledger_path, read_only=False) as ledger:
                acknowledge_kill_switch(
                    ledger,
                    clock=context.clock,
                    operator_note=str(args.ack_kill_switch),
                    rebaseline_peak_equity=bool(args.rebaseline_peak_equity),
                )
                ledger.checkpoint()
                snapshot = ledger.build_status_snapshot(recent_fills_limit=int(args.recent_fills))
        else:
            with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
                snapshot = ledger.build_status_snapshot(recent_fills_limit=int(args.recent_fills))
    except (ExecutionError, OSError, PortfolioError, ValueError) as exc:
        err.write(f"Status inspection failed: {exc}\n")
        return 1

    if args.as_json:
        out.write(json.dumps(snapshot.to_dict(), indent=2) + "\n")
    else:
        out.write(snapshot.format_text_report())
    return 0


def run_cli(
    argv: Sequence[str],
    *,
    context: RuntimeContext,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse CLI arguments and dispatch against an explicit RuntimeContext."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()

    with redirect_stdout(out), redirect_stderr(err):
        args = parser.parse_args(list(argv))

    command: str = args.command
    if command == "health":
        return _handle_health(context, as_json=bool(args.as_json), out=out)

    if command == "data":
        data_command: str = args.data_command
        if data_command == "sync":
            return _handle_data_sync(args, context=context, out=out, err=err)
        return _handle_data_universe(args, out=out, err=err)

    if command == "research":
        return _handle_research(args, context=context, out=out, err=err)

    if command == "backtest":
        return _handle_backtest(args, out=out, err=err)

    if command == "trade":
        return _handle_trade(args, context=context, out=out, err=err)

    if command == "status":
        return _handle_status(args, context=context, out=out, err=err)

    err.write(f"Unknown command: {command!r}\n")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point used by the `alphagpt` and `alphagpt-binance` console scripts."""
    raw_argv = sys.argv[1:] if argv is None else argv
    with HttpxTransport() as transport:
        context = RuntimeContext(clock=SystemClock(), http=transport, environ=os.environ)
        return run_cli(raw_argv, context=context)
