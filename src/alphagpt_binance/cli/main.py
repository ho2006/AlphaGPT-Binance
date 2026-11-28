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
    "backtest": "#6",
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
    subparsers.add_parser(
        "backtest",
        help="Run standalone compounding BacktestBroker historical replay for a Factor Portfolio.",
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

    summary = result.summary
    out.write(
        f"Universe summary [{summary.start_utc} .. {summary.end_utc}] | "
        f"frequency={summary.frequency} | hysteresis=enter<={summary.enter_rank}/"
        f"exit>{summary.exit_rank} | min_listing={summary.min_listing_days}d | "
        f"delisting_lead={summary.delisting_lead_hours}h\n"
    )
    out.write(
        f"Decision Bars={summary.decision_bar_count} | rebalances={summary.rebalance_count} | "
        f"members(min/mean/max)={summary.min_member_count}/"
        f"{summary.mean_member_count:.1f}/{summary.max_member_count} | "
        f"unique={summary.unique_member_count} | excluded={summary.excluded_contract_count}\n"
    )
    out.write(
        f"Rotation turnover(mean/max)={summary.mean_rebalance_turnover:.2%}/"
        f"{summary.max_rebalance_turnover:.2%} | entries={summary.total_entries} | "
        f"exits={summary.total_exits} (rank={summary.rank_exit_count}, "
        f"delisting={summary.delisting_exit_count}, halt={summary.halt_exit_count}) | "
        f"force_flatten_events={summary.force_flatten_event_count}\n"
    )
    if summary.excluded_by_reason:
        reasons = ", ".join(f"{k}={v}" for k, v in summary.excluded_by_reason.items())
        out.write(f"Excluded contracts: {reasons}\n")

    if result.snapshots:
        out.write("Rebalance schedule:\n")
        for snap in result.snapshots:
            preview = ", ".join(snap.members[:8])
            if len(snap.members) > 8:
                preview = f"{preview}, ... (+{len(snap.members) - 8})"
            out.write(
                f"  {snap.decision_bar_utc} | n={len(snap.members)} | "
                f"+{len(snap.entered)}/-{len(snap.exited)} | "
                f"turnover={snap.turnover:.2%} | [{preview}]\n"
            )

    exit_events = [ev for ev in result.events if ev.action == "exit"]
    if exit_events:
        out.write("Exit & delisting events:\n")
        for ev in exit_events:
            out.write(
                f"  {ev.decision_bar_utc} | {ev.symbol} | reason={ev.reason} | "
                f"force_flatten={ev.force_flatten}\n"
            )

    if exported_paths is not None:
        out.write(f"Exported Universe outputs to {args.export_dir}\n")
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

    tracking = _UNIMPLEMENTED_COMMANDS[command]
    err.write(f"Command '{command}' is not yet implemented (tracked in {tracking}).\n")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point used by the `alphagpt` and `alphagpt-binance` console scripts."""
    raw_argv = sys.argv[1:] if argv is None else argv
    with HttpxTransport() as transport:
        context = RuntimeContext(clock=SystemClock(), http=transport)
        return run_cli(raw_argv, context=context)
