"""Unified CLI entry point for AlphaGPT-Binance."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from typing import TextIO

from alphagpt_binance import __version__
from alphagpt_binance.research import research_dependencies_available
from alphagpt_binance.runtime import Clock, HttpTransport, HttpxTransport, SystemClock

COMMAND_NAMES: tuple[str, ...] = (
    "health",
    "data",
    "research",
    "backtest",
    "trade",
    "status",
)

_UNIMPLEMENTED_COMMANDS: dict[str, str] = {
    "data": "#3/#4",
    "research": "#7/#8",
    "backtest": "#6",
    "trade": "#9/#10/#11",
    "status": "#9",
}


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

    subparsers.add_parser(
        "data",
        help="Synchronize Binance USD-M Parquet market data and inspect the dynamic Universe.",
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

    tracking = _UNIMPLEMENTED_COMMANDS[command]
    err.write(f"Command '{command}' is not yet implemented (tracked in {tracking}).\n")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point used by the `alphagpt` and `alphagpt-binance` console scripts."""
    raw_argv = sys.argv[1:] if argv is None else argv
    with HttpxTransport() as transport:
        context = RuntimeContext(clock=SystemClock(), http=transport)
        return run_cli(raw_argv, context=context)
