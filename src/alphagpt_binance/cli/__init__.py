"""Unified CLI bootstrap for AlphaGPT-Binance."""

from __future__ import annotations

from alphagpt_binance.cli.main import COMMAND_NAMES, RuntimeContext, build_parser, main, run_cli

__all__ = [
    "COMMAND_NAMES",
    "RuntimeContext",
    "build_parser",
    "main",
    "run_cli",
]
