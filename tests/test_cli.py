"""Behavior tests for the unified AlphaGPT-Binance CLI bootstrap seam."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from alphagpt_binance import __version__
from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.runtime import HttpRequest, HttpResponse, InMemoryHttpTransport, ManualClock


def _test_context() -> RuntimeContext:
    clock = ManualClock(datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC))
    http = InMemoryHttpTransport(
        lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
    )
    return RuntimeContext(clock=clock, http=http)


def test_cli_version_flag_outputs_package_version() -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with pytest.raises(SystemExit) as exc_info:
        run_cli(["--version"], context=_test_context(), stdout=stdout, stderr=stderr)
    assert exc_info.value.code == 0
    assert stdout.getvalue().strip() == f"alphagpt-binance {__version__}"


def test_cli_health_json_uses_injected_clock_and_reports_pure_cpu_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(["health", "--json"], context=_test_context(), stdout=stdout, stderr=stderr)

    assert exit_code == 0
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["status"] == "ok"
    assert payload["version"] == __version__
    assert payload["runtime_mode"] == "pure-cpu"
    assert payload["timestamp_utc"] == "2026-01-01T00:00:00Z"
    assert payload["research_extra_available"] is False
    assert payload["commands"] == ["health", "data", "research", "backtest", "trade", "status"]


def test_cli_health_default_text_output_is_human_readable() -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(["health"], context=_test_context(), stdout=stdout, stderr=stderr)

    assert exit_code == 0
    assert stderr.getvalue() == ""
    text = stdout.getvalue()
    assert f"alphagpt-binance {__version__}" in text
    assert "pure-cpu" in text
    assert "2026-01-01T00:00:00Z" in text


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["health", "--help"],
        ["data", "--help"],
        ["data", "sync", "--help"],
        ["data", "universe", "--help"],
        ["research", "--help"],
        ["backtest", "--help"],
        ["trade", "--help"],
        ["status", "--help"],
    ],
)
def test_cli_help_succeeds_for_root_and_all_subcommands(argv: list[str]) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with pytest.raises(SystemExit) as exc_info:
        run_cli(argv, context=_test_context(), stdout=stdout, stderr=stderr)
    assert exc_info.value.code == 0
    assert stdout.getvalue().strip() != ""


@pytest.mark.parametrize("mode", ["canary", "live"])
def test_cli_trade_canary_and_live_require_env_credentials_and_forbid_secret_flags(
    tmp_path: Path,
    mode: str,
) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            "trade",
            "--mode",
            mode,
            "--seed-factors",
            "momentum_24h",
            "--ledger",
            str(tmp_path / f"{mode}.sqlite"),
        ],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 1
    assert "BINANCE_API_KEY" in stderr.getvalue()

    # Credentials must NEVER be accepted as CLI flags.
    with pytest.raises(SystemExit) as exc_info:
        run_cli(
            ["trade", "--mode", mode, "--api-key", "forbid"],
            context=_test_context(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
    assert exc_info.value.code == 2


def test_cli_trade_dry_run_requires_portfolio_config_or_existing_ledger(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        ["trade", "--mode", "dry-run", "--ledger", str(tmp_path / "missing.sqlite")],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )
    assert exit_code == 1
    assert "--portfolio-config" in stderr.getvalue()


def test_cli_status_reports_missing_ledger_cleanly(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        ["status", "--ledger", str(tmp_path / "missing.sqlite")],
        context=_test_context(),
        stdout=stdout,
        stderr=stderr,
    )
    assert exit_code == 1
    assert "does not exist" in stderr.getvalue().lower()


def test_cli_trade_rejects_non_canonical_mode_names() -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with pytest.raises(SystemExit) as exc_info:
        run_cli(["trade", "--mode", "paper"], context=_test_context(), stdout=stdout, stderr=stderr)
    assert exc_info.value.code == 2
    assert "invalid choice" in stderr.getvalue()


def test_cli_module_entry_point_runs_in_clean_subprocess() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "alphagpt_binance", "health", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "ok"
    assert payload["version"] == __version__
    assert payload["runtime_mode"] == "pure-cpu"
    assert isinstance(payload["research_extra_available"], bool)


def test_runtime_context_uses_provided_http_transport_without_touching_network() -> None:
    transport = InMemoryHttpTransport(
        lambda req: HttpResponse(status_code=200, headers={}, body=b"ok", url=req.url)
    )
    ctx = RuntimeContext(
        clock=ManualClock(datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)),
        http=transport,
    )
    resp = ctx.http.send(HttpRequest(method="GET", url="https://fapi.binance.com/fapi/v1/ping"))
    assert resp.status_code == 200
    assert len(transport.recorded_requests) == 1
