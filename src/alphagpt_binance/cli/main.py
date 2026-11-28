"""Unified CLI entry point for AlphaGPT-Binance."""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TextIO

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
    BacktestConfig,
    CostModelConfig,
    ExecutionError,
    run_backtest,
)
from alphagpt_binance.factors import FactorError, get_seed_factor
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorWeight,
    MacroOffsetConfig,
    PortfolioError,
    RiskEnvelopeConfig,
    load_portfolio_config,
)
from alphagpt_binance.research import research_dependencies_available
from alphagpt_binance.runtime import (
    Clock,
    HttpTransport,
    HttpTransportError,
    HttpxTransport,
    SystemClock,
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

_UNIMPLEMENTED_COMMANDS: dict[str, str] = {
    "research": "#7/#8",
    "trade": "#9/#10/#11",
    "status": "#9",
}

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Injected outer runtime seams supplied to CLI commands."""

    clock: Clock
    http: HttpTransport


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
    data_universe_parser.add_argument(
        "--frequency",
        choices=("weekly", "monthly"),
        default="weekly",
        help="Rebalance cadence at UTC 00:00 boundaries (default: weekly).",
    )
    data_universe_parser.add_argument(
        "--enter-rank",
        type=int,
        default=25,
        help="Maximum rolling quote-volume rank required to enter the Universe (default: 25).",
    )
    data_universe_parser.add_argument(
        "--exit-rank",
        type=int,
        default=35,
        help="Maximum rolling quote-volume rank retained before exiting (default: 35).",
    )
    data_universe_parser.add_argument(
        "--min-listing-days",
        type=int,
        default=30,
        help="Minimum continuous listing age in days before eligibility (default: 30).",
    )
    data_universe_parser.add_argument(
        "--volume-lookback-days",
        type=int,
        default=30,
        help="Rolling quote-volume ranking lookback window in days (default: 30).",
    )
    data_universe_parser.add_argument(
        "--delisting-lead-hours",
        type=int,
        default=24,
        help="Advance hours before scheduled delisting to trigger forced flattening (default: 24).",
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

    subparsers.add_parser(
        "research",
        help="Run Purged Walk-Forward validation, Baseline Suite evaluation, and Factor discovery.",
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
    backtest_parser.add_argument(
        "--universe-frequency",
        choices=("weekly", "monthly"),
        default="weekly",
        help="Dynamic Universe rebalance cadence (default: weekly).",
    )
    backtest_parser.add_argument(
        "--enter-rank",
        type=int,
        default=25,
        help="Dynamic Universe entry rank limit (default: 25).",
    )
    backtest_parser.add_argument(
        "--exit-rank",
        type=int,
        default=35,
        help="Dynamic Universe exit rank limit (default: 35).",
    )
    backtest_parser.add_argument(
        "--min-listing-days",
        type=int,
        default=30,
        help="Dynamic Universe minimum listing age in days (default: 30).",
    )
    backtest_parser.add_argument(
        "--volume-lookback-days",
        type=int,
        default=30,
        help="Dynamic Universe quote-volume ranking lookback in days (default: 30).",
    )
    backtest_parser.add_argument(
        "--delisting-lead-hours",
        type=int,
        default=24,
        help="Dynamic Universe pre-delisting forced-flatten lead in hours (default: 24).",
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
        default="dry-run",
        help="Execution mode (default: dry-run).",
    )

    subparsers.add_parser(
        "status",
        help="Inspect runtime equity, open positions, Funding Settlement ledger, and attribution.",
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
        config = UniverseConfig(
            frequency=args.frequency,
            enter_rank=int(args.enter_rank),
            exit_rank=int(args.exit_rank),
            min_listing_days=int(args.min_listing_days),
            volume_lookback_days=int(args.volume_lookback_days),
            delisting_lead_hours=int(args.delisting_lead_hours),
        )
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
    macro = risk.macro_offset
    if args.macro_offset is not None:
        macro = MacroOffsetConfig(
            enabled=bool(args.macro_offset),
            max_net_exposure=macro.max_net_exposure,
            lookback_bars=macro.lookback_bars,
            reference_symbol=macro.reference_symbol,
            scale_return=macro.scale_return,
        )

    max_gross = (
        float(args.max_gross_leverage)
        if args.max_gross_leverage is not None
        else risk.max_gross_leverage
    )
    base_gross = min(risk.base_gross_leverage, max_gross)
    max_single = (
        float(args.max_single_exposure)
        if args.max_single_exposure is not None
        else risk.max_single_exposure
    )
    ntb = float(args.no_trade_band) if args.no_trade_band is not None else risk.no_trade_band
    cadence = (
        int(args.cadence_hours)
        if args.cadence_hours is not None
        else base_cfg.rebalance_cadence_hours
    )

    updated_risk = RiskEnvelopeConfig(
        base_gross_leverage=base_gross,
        max_gross_leverage=max_gross,
        max_single_exposure=max_single,
        max_net_exposure=risk.max_net_exposure,
        no_trade_band=ntb,
        target_annual_volatility=risk.target_annual_volatility,
        vol_lookback_bars=risk.vol_lookback_bars,
        vol_min_observations=risk.vol_min_observations,
        vol_scale_min=risk.vol_scale_min,
        vol_scale_max=risk.vol_scale_max,
        annualization_hours=risk.annualization_hours,
        drawdown_half_threshold=risk.drawdown_half_threshold,
        drawdown_kill_threshold=risk.drawdown_kill_threshold,
        min_active_contracts=risk.min_active_contracts,
        score_normalization=risk.score_normalization,
        score_clip=risk.score_clip,
        macro_offset=macro,
    )
    return FactorPortfolioConfig(
        name=base_cfg.name,
        factors=base_cfg.factors,
        risk_envelope=updated_risk,
        rebalance_cadence_hours=cadence,
        description=base_cfg.description,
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
        universe_cfg = UniverseConfig(
            frequency=args.universe_frequency,
            enter_rank=int(args.enter_rank),
            exit_rank=int(args.exit_rank),
            min_listing_days=int(args.min_listing_days),
            volume_lookback_days=int(args.volume_lookback_days),
            delisting_lead_hours=int(args.delisting_lead_hours),
        )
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
        err.write(f"Backtest failed: {exc}\n")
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

    if command == "backtest":
        return _handle_backtest(args, out=out, err=err)

    tracking = _UNIMPLEMENTED_COMMANDS[command]
    err.write(f"Command '{command}' is not yet implemented (tracked in {tracking}).\n")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point used by the `alphagpt` and `alphagpt-binance` console scripts."""
    raw_argv = sys.argv[1:] if argv is None else argv
    with HttpxTransport() as transport:
        context = RuntimeContext(clock=SystemClock(), http=transport)
        return run_cli(raw_argv, context=context)
