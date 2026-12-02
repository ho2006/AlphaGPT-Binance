"""Behavior tests for Kill-Switch guard, structured JSON logs, Webhook notifier, and lifecycle.

Pre-agreed outer testing seams exercised (from #1):
1. Outer Network & Clock Seam (`Clock`, `HttpTransport`, `MarketStream`)
2. Unified `Broker` Protocol Seam (`Broker`, `DryRunBroker`)
"""

from __future__ import annotations

import io
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data.models import ContractSpec
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    BarMarketState,
    CostModelConfig,
    ExecutionError,
    FillReason,
    PositionSnapshot,
    RebalanceResult,
    ReconciliationReport,
)
from alphagpt_binance.execution.dry_run_broker import DryRunBroker, DryRunBrokerConfig
from alphagpt_binance.execution.dry_run_runner import DryRunConfig, DryRunSession, run_dry_run
from alphagpt_binance.execution.feed import DecisionBarSnapshot
from alphagpt_binance.execution.kill_switch import (
    KillSwitchActiveError,
    KillSwitchConfig,
    KillSwitchGuard,
    acknowledge_kill_switch,
)
from alphagpt_binance.execution.ledger import SQLiteAuditLedger
from alphagpt_binance.execution.lifecycle import GracefulShutdownController
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookConfig,
    WebhookNotifier,
    WebhookProvider,
)
from alphagpt_binance.factors import get_seed_factor
from alphagpt_binance.factors.panel import FactorPanel
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorWeight,
    MacroOffsetConfig,
    RiskEnvelopeConfig,
)
from alphagpt_binance.portfolio.construction import BarAttribution
from alphagpt_binance.runtime import (
    BookTickerEvent,
    ClosedKlineEvent,
    HttpRequest,
    HttpResponse,
    HttpTransportError,
    HttpxTransport,
    InMemoryHttpTransport,
    InMemoryMarketStream,
    ManualClock,
    MarketStreamEvent,
    MarkPriceEvent,
)


def test_structured_json_logger_emits_utc_iso_lines_and_redacts_secrets() -> None:
    clock = ManualClock(datetime(2026, 2, 1, 12, 30, 45, tzinfo=UTC))
    buf = io.StringIO()
    logger = StructuredJsonLogger(clock=clock, mode="dry-run", stream=buf)

    logger.info(
        "rebalance_completed",
        decision_bar_ms=1_770_000_000_000,
        equity=10_250.5,
        api_key="live-key-secret-value",
        BINANCE_API_SECRET="super-secret-hmac",
        headers={"X-MBX-APIKEY": "header-key-123", "Content-Type": "application/json"},
        nested={"signature": "deadbeef", "token": "bot-token-xyz", "safe_metric": 42},
        request_url="https://fapi.binance.com/fapi/v1/order?symbol=BTCUSDT&signature=abc123def",
        telegram_url="https://api.telegram.org/bot123456:SECRET_BOT_TOKEN/sendMessage",
    )

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["time_utc"] == "2026-02-01T12:30:45Z"
    assert record["level"] == "INFO"
    assert record["event"] == "rebalance_completed"
    assert record["mode"] == "dry-run"
    assert record["fields"]["equity"] == 10_250.5
    assert record["fields"]["headers"]["Content-Type"] == "application/json"
    assert record["fields"]["nested"]["safe_metric"] == 42

    raw_output = buf.getvalue()
    for leaked in (
        "live-key-secret-value",
        "super-secret-hmac",
        "header-key-123",
        "deadbeef",
        "bot-token-xyz",
        "abc123def",
        "SECRET_BOT_TOKEN",
    ):
        assert leaked not in raw_output

    assert record["fields"]["api_key"] == "[REDACTED]"
    assert record["fields"]["BINANCE_API_SECRET"] == "[REDACTED]"
    assert record["fields"]["headers"]["X-MBX-APIKEY"] == "[REDACTED]"
    assert record["fields"]["nested"]["signature"] == "[REDACTED]"
    assert record["fields"]["nested"]["token"] == "[REDACTED]"


def _sample_account(*, equity: float = 10_250.0, drawdown: float = 0.02) -> AccountSnapshot:
    return AccountSnapshot(
        decision_bar_ms=1_770_000_000_000,
        wallet_balance=10_150.0,
        unrealized_pnl=100.0,
        equity=equity,
        maintenance_margin=50.0,
        margin_ratio=0.005,
        gross_notional=12_000.0,
        net_notional=200.0,
        gross_leverage=1.17,
        net_exposure=0.02,
        peak_equity=equity / (1.0 - drawdown) if drawdown < 1.0 else equity,
        drawdown=drawdown,
        liquidated=False,
        liquidation_count=0,
        cumulative_fees=12.5,
        cumulative_slippage_cost=3.2,
        cumulative_funding_pnl=18.4,
        cumulative_realized_pnl=150.0,
    )


def _sample_positions() -> dict[str, PositionSnapshot]:
    return {
        "BTCUSDT": PositionSnapshot(
            symbol="BTCUSDT",
            quantity=0.1,
            entry_price=60_000.0,
            mark_price=61_000.0,
            notional=6_100.0,
            unrealized_pnl=100.0,
            maintenance_margin=30.5,
        ),
        "ETHUSDT": PositionSnapshot(
            symbol="ETHUSDT",
            quantity=-2.0,
            entry_price=2_950.0,
            mark_price=2_950.0,
            notional=-5_900.0,
            unrealized_pnl=0.0,
            maintenance_margin=29.5,
        ),
    }


def _sample_attribution() -> BarAttribution:
    return BarAttribution(
        decision_bar_ms=1_770_000_000_000,
        symbols=("BTCUSDT", "ETHUSDT"),
        factor_names=("momentum_24h", "funding_carry_24h"),
        composite_scores={"BTCUSDT": 1.2, "ETHUSDT": -1.1},
        raw_target_exposures={"BTCUSDT": 0.6, "ETHUSDT": -0.58},
        target_exposures={"BTCUSDT": 0.6, "ETHUSDT": -0.58},
        factor_score_contributions={
            "momentum_24h": {"BTCUSDT": 0.8, "ETHUSDT": -0.7},
            "funding_carry_24h": {"BTCUSDT": 0.4, "ETHUSDT": -0.4},
        },
        factor_exposure_contributions={
            "momentum_24h": {"BTCUSDT": 0.4, "ETHUSDT": -0.38},
            "funding_carry_24h": {"BTCUSDT": 0.2, "ETHUSDT": -0.20},
        },
        macro_offset_exposures={"BTCUSDT": 0.0, "ETHUSDT": 0.0},
    )


@pytest.mark.parametrize(
    ("provider", "chat_id"),
    [
        ("telegram", "-1001234567890"),
        ("feishu", None),
        ("dingtalk", None),
        ("discord", None),
        ("generic", None),
    ],
)
def test_webhook_notifier_formats_rebalance_summary_and_urgent_alerts_for_all_providers(
    provider: WebhookProvider,
    chat_id: str | None,
) -> None:
    clock = ManualClock(datetime(2026, 2, 1, 13, 0, 0, tzinfo=UTC))
    http = InMemoryHttpTransport(
        lambda req: HttpResponse(status_code=200, headers={}, body=b'{"ok":true}', url=req.url)
    )
    notifier = WebhookNotifier(
        http=http,
        clock=clock,
        config=WebhookConfig(
            provider=provider,
            url="https://hooks.example.com/notify",
            chat_id=chat_id,
        ),
    )

    rebal_res = notifier.notify_rebalance_summary(
        mode="dry-run",
        portfolio_name="usdm_alpha_v1",
        decision_bar_ms=1_770_000_000_000,
        account=_sample_account(),
        positions=_sample_positions(),
        fill_count=2,
        bar_funding_pnl=4.25,
        attribution=_sample_attribution(),
    )
    assert rebal_res.delivered is True
    assert rebal_res.status_code == 200

    brake_res = notifier.notify_drawdown_brake(
        mode="dry-run",
        portfolio_name="usdm_alpha_v1",
        decision_bar_ms=1_770_000_000_000,
        account=_sample_account(equity=8_400.0, drawdown=0.16),
        drawdown_half_threshold=0.15,
        drawdown_scale=0.5,
    )
    assert brake_res.delivered is True

    ks_res = notifier.notify_kill_switch(
        mode="dry-run",
        portfolio_name="usdm_alpha_v1",
        reason="hard_drawdown",
        triggered_at_ms=clock.now_ms(),
        flattened=True,
        flatten_fill_count=2,
        details={"drawdown": 0.26, "threshold": 0.25},
    )
    assert ks_res.delivered is True

    exc_res = notifier.notify_runtime_exception(
        mode="dry-run",
        portfolio_name="usdm_alpha_v1",
        error_type="HttpTransportError",
        error_message="connection reset by peer",
        decision_bar_ms=1_770_000_000_000,
    )
    assert exc_res.delivered is True

    assert len(http.recorded_requests) == 4
    rebal_payload = json.loads((http.recorded_requests[0].body or b"").decode("utf-8"))
    ks_payload = json.loads((http.recorded_requests[2].body or b"").decode("utf-8"))

    if provider == "telegram":
        assert rebal_payload["chat_id"] == chat_id
        assert "usdm_alpha_v1" in rebal_payload["text"]
        assert "10,250.00" in rebal_payload["text"]
        assert "momentum_24h" in rebal_payload["text"]
        assert "Kill-Switch" in ks_payload["text"]
        assert "hard_drawdown" in ks_payload["text"]
    elif provider == "feishu":
        assert rebal_payload["msg_type"] == "text"
        assert "usdm_alpha_v1" in rebal_payload["content"]["text"]
        assert "Kill-Switch" in ks_payload["content"]["text"]
    elif provider == "dingtalk":
        assert rebal_payload["msgtype"] == "text"
        assert "usdm_alpha_v1" in rebal_payload["text"]["content"]
        assert "Kill-Switch" in ks_payload["text"]["content"]
    elif provider == "discord":
        assert "usdm_alpha_v1" in rebal_payload["content"]
        assert len(rebal_payload["content"]) <= 2000
        assert "Kill-Switch" in ks_payload["content"]
    else:
        assert rebal_payload["event"] == "rebalance_summary"
        assert "time_utc" in rebal_payload
        assert "timestamp_utc" not in rebal_payload
        assert rebal_payload["fields"]["equity"] == 10_250.0
        assert "momentum_24h" in rebal_payload["fields"]["factor_attribution"]
        assert ks_payload["event"] == "kill_switch_triggered"
        assert ks_payload["severity"] == "critical"
        assert "time_utc" in ks_payload
        assert "timestamp_utc" not in ks_payload


def test_webhook_notifier_is_fault_isolated_on_transport_and_http_errors() -> None:
    clock = ManualClock(datetime(2026, 2, 1, 13, 0, 0, tzinfo=UTC))
    log_buf = io.StringIO()
    logger = StructuredJsonLogger(clock=clock, mode="dry-run", stream=log_buf)

    # 1. Transport exception never raises
    def _raise_transport(_req: HttpRequest) -> HttpResponse:
        raise HttpTransportError("simulated DNS outage")

    notifier_err = WebhookNotifier(
        http=InMemoryHttpTransport(_raise_transport),
        clock=clock,
        config=WebhookConfig(provider="discord", url="https://discord.com/api/webhooks/1/secret"),
        logger=logger,
    )
    res1 = notifier_err.notify_kill_switch(
        mode="dry-run",
        portfolio_name="p1",
        reason="stale_market_data",
        triggered_at_ms=clock.now_ms(),
        flattened=False,
        flatten_fill_count=0,
        details={"lag_ms": 75_000},
    )
    assert res1.delivered is False
    assert res1.status_code is None
    assert res1.error is not None and "DNS outage" in res1.error

    # 2. HTTP 500 never raises
    notifier_500 = WebhookNotifier(
        http=InMemoryHttpTransport(
            lambda req: HttpResponse(status_code=503, headers={}, body=b"unavailable", url=req.url)
        ),
        clock=clock,
        config=WebhookConfig(
            provider="feishu", url="https://open.feishu.cn/open-apis/bot/v2/hook/tok"
        ),
        logger=logger,
    )
    res2 = notifier_500.notify_runtime_exception(
        mode="dry-run",
        portfolio_name="p1",
        error_type="RuntimeError",
        error_message="boom",
    )
    assert res2.delivered is False
    assert res2.status_code == 503

    # Verify structured warning logs were emitted and did NOT leak webhook token
    log_text = log_buf.getvalue()
    assert "webhook_delivery_failed" in log_text
    assert "/1/secret" not in log_text
    assert "/hook/tok" not in log_text


def test_webhook_notifier_delivers_over_real_loopback_httpx_transport() -> None:
    received: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append(json.loads(raw.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"accepted"}')

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        clock = ManualClock(datetime(2026, 2, 1, 14, 0, 0, tzinfo=UTC))
        with HttpxTransport(trust_env=False) as http:
            notifier = WebhookNotifier(
                http=http,
                clock=clock,
                config=WebhookConfig(
                    provider="generic",
                    url=f"http://127.0.0.1:{port}/webhook",
                ),
            )
            res = notifier.notify_kill_switch(
                mode="dry-run",
                portfolio_name="loopback_portfolio",
                reason="reconciliation_mismatch",
                triggered_at_ms=clock.now_ms(),
                flattened=True,
                flatten_fill_count=1,
                details={"equity_discrepancy": 25.0},
            )
            assert res.delivered is True
            assert res.status_code == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert len(received) == 1
    assert received[0]["event"] == "kill_switch_triggered"
    assert received[0]["fields"]["reason"] == "reconciliation_mismatch"


def _make_test_spec(symbol: str) -> ContractSpec:
    return ContractSpec(
        symbol=symbol,
        pair=symbol,
        contract_type="PERPETUAL",
        status="TRADING",
        base_asset=symbol.removesuffix("USDT"),
        quote_asset="USDT",
        margin_asset="USDT",
        onboard_date_ms=0,
        delivery_date_ms=4_133_404_800_000,
        price_precision=2,
        quantity_precision=3,
        tick_size=0.01,
        step_size=0.001,
        min_qty=0.001,
        min_notional=5.0,
        maint_margin_percent=2.5,
        required_margin_percent=5.0,
        funding_interval_hours=8,
        metadata_source="test",
        synced_at_ms=0,
    )


def _make_test_portfolio() -> FactorPortfolioConfig:
    return FactorPortfolioConfig(
        name="ops_safety_portfolio",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.5,
            no_trade_band=0.01,
            target_annual_volatility=None,
            drawdown_half_threshold=0.15,
            drawdown_kill_threshold=0.25,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=1,
    )


def _open_broker_with_btc_position(bar_ms: int, price: float = 100.0) -> DryRunBroker:
    broker = DryRunBroker(
        specs={"BTCUSDT": _make_test_spec("BTCUSDT"), "ETHUSDT": _make_test_spec("ETHUSDT")},
        config=DryRunBrokerConfig(
            initial_equity=10_000.0,
            cost_model=CostModelConfig(
                taker_fee_rate=0.0, base_slippage_bps=0.0, cost_multiplier=0.0
            ),
            use_bbo_fills=False,
        ),
    )
    broker.advance_bar(
        bar_ms,
        {
            "BTCUSDT": BarMarketState(
                decision_bar_ms=bar_ms,
                open_time_ms=bar_ms - 3_600_000,
                close=price,
                high=price,
                low=price,
                quote_volume=10_000_000.0,
                mark_close=price,
                mark_high=price,
                mark_low=price,
            ),
            "ETHUSDT": BarMarketState(
                decision_bar_ms=bar_ms,
                open_time_ms=bar_ms - 3_600_000,
                close=50.0,
                high=50.0,
                low=50.0,
                quote_volume=10_000_000.0,
                mark_close=50.0,
                mark_high=50.0,
                mark_low=50.0,
            ),
        },
    )
    broker.execute_target_exposures(bar_ms, {"BTCUSDT": 1.0, "ETHUSDT": 0.0})
    assert "BTCUSDT" in broker.get_positions()
    return broker


def test_kill_switch_guard_triggers_on_hard_drawdown_with_and_without_flatten(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC))
    bar_ms = clock.now_ms()
    portfolio = _make_test_portfolio()

    # Case A: flatten_on_kill_switch=True -> closes open positions immediately
    http_a = InMemoryHttpTransport(
        lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
    )
    log_a = io.StringIO()
    logger_a = StructuredJsonLogger(clock=clock, mode="dry-run", stream=log_a)
    notifier_a = WebhookNotifier(
        http=http_a,
        clock=clock,
        config=WebhookConfig(provider="generic", url="https://hooks.example.com/ks"),
        logger=logger_a,
    )
    broker_a = _open_broker_with_btc_position(bar_ms, price=100.0)
    # Price drops 26% -> drawdown = 0.26 >= 0.25
    bar2_ms = bar_ms + 3_600_000
    broker_a.advance_bar(
        bar2_ms,
        {
            "BTCUSDT": BarMarketState(
                decision_bar_ms=bar2_ms,
                open_time_ms=bar_ms,
                close=74.0,
                high=100.0,
                low=74.0,
                quote_volume=10_000_000.0,
                mark_close=74.0,
                mark_high=100.0,
                mark_low=74.0,
            ),
            "ETHUSDT": BarMarketState(
                decision_bar_ms=bar2_ms,
                open_time_ms=bar_ms,
                close=50.0,
                high=50.0,
                low=50.0,
                quote_volume=10_000_000.0,
                mark_close=50.0,
                mark_high=50.0,
                mark_low=50.0,
            ),
        },
    )
    with SQLiteAuditLedger(tmp_path / "ks_flatten.sqlite") as ledger_a:
        ledger_a.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard_a = KillSwitchGuard(
            ledger=ledger_a,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(drawdown_kill_threshold=0.25, flatten_on_kill_switch=True),
            logger=logger_a,
            notifier=notifier_a,
        )
        ev = guard_a.check_drawdown(
            broker_a.get_account_snapshot(),
            decision_bar_ms=bar2_ms,
            broker=broker_a,
        )
        assert ev is not None
        assert ev.reason == "hard_drawdown"
        assert ev.flattened is True
        assert ev.flatten_fill_count == 1
        assert broker_a.get_positions() == {}
        state_a = ledger_a.load_state()
        assert state_a is not None and state_a.kill_switch_active is True
        assert state_a.kill_switch_reason == "hard_drawdown"
        assert len(http_a.recorded_requests) == 1
        assert "kill_switch_triggered" in log_a.getvalue()

    # Case B: flatten_on_kill_switch=False -> latches without placing flatten orders
    broker_b = _open_broker_with_btc_position(bar_ms, price=100.0)
    broker_b.advance_bar(
        bar2_ms,
        {
            "BTCUSDT": BarMarketState(
                decision_bar_ms=bar2_ms,
                open_time_ms=bar_ms,
                close=74.0,
                high=100.0,
                low=74.0,
                quote_volume=10_000_000.0,
                mark_close=74.0,
                mark_high=100.0,
                mark_low=74.0,
            ),
            "ETHUSDT": BarMarketState(
                decision_bar_ms=bar2_ms,
                open_time_ms=bar_ms,
                close=50.0,
                high=50.0,
                low=50.0,
                quote_volume=10_000_000.0,
                mark_close=50.0,
                mark_high=50.0,
                mark_low=50.0,
            ),
        },
    )
    with SQLiteAuditLedger(tmp_path / "ks_no_flatten.sqlite") as ledger_b:
        ledger_b.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard_b = KillSwitchGuard(
            ledger=ledger_b,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(drawdown_kill_threshold=0.25, flatten_on_kill_switch=False),
        )
        ev_b = guard_b.check_drawdown(
            broker_b.get_account_snapshot(),
            decision_bar_ms=bar2_ms,
            broker=broker_b,
        )
        assert ev_b is not None
        assert ev_b.flattened is False
        assert ev_b.flatten_fill_count == 0
        assert "BTCUSDT" in broker_b.get_positions()
        state_b = ledger_b.load_state()
        assert state_b is not None and state_b.kill_switch_active is True


def test_kill_switch_guard_triggers_on_stale_data_order_failures_and_reconciliation_mismatch(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC))
    bar_ms = clock.now_ms()
    portfolio = _make_test_portfolio()

    # 1. Stale market data (> 60_000 ms)
    with SQLiteAuditLedger(tmp_path / "ks_stale.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard = KillSwitchGuard(
            ledger=ledger,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(stale_feed_threshold_ms=60_000, flatten_on_kill_switch=True),
        )
        broker = _open_broker_with_btc_position(bar_ms)
        # 60s exact is NOT stale
        clock.advance(60.0)
        assert (
            guard.check_market_freshness(
                event_received_at_ms=bar_ms, decision_bar_ms=bar_ms, broker=broker
            )
            is None
        )
        # 60.001s (> 60_000 ms) triggers Kill-Switch and flattens
        clock.advance(1.0)
        ev_stale = guard.check_market_freshness(
            event_received_at_ms=bar_ms, decision_bar_ms=bar_ms, broker=broker
        )
        assert ev_stale is not None
        assert ev_stale.reason == "stale_market_data"
        assert ev_stale.flattened is True
        assert broker.get_positions() == {}
        st = ledger.load_state()
        assert st is not None and st.kill_switch_active is True
        assert st.kill_switch_reason == "stale_market_data"

    # 2. Consecutive order failures (>= 3), with counter reset on success
    with SQLiteAuditLedger(tmp_path / "ks_orders.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard = KillSwitchGuard(
            ledger=ledger,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(max_consecutive_order_failures=3, flatten_on_kill_switch=False),
        )
        assert guard.record_order_failure(error="timeout 1", decision_bar_ms=bar_ms) is None
        assert guard.record_order_failure(error="timeout 2", decision_bar_ms=bar_ms) is None
        guard.record_order_success()
        assert guard.consecutive_order_failures == 0
        assert guard.record_order_failure(error="err 1", decision_bar_ms=bar_ms) is None
        assert guard.record_order_failure(error="err 2", decision_bar_ms=bar_ms) is None
        ev_ord = guard.record_order_failure(error="err 3", decision_bar_ms=bar_ms)
        assert ev_ord is not None
        assert ev_ord.reason == "consecutive_order_failures"
        st = ledger.load_state()
        assert st is not None and st.kill_switch_active is True
        assert st.kill_switch_reason == "consecutive_order_failures"

    # 3. Reconciliation mismatch (not report.in_sync)
    with SQLiteAuditLedger(tmp_path / "ks_recon.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard = KillSwitchGuard(
            ledger=ledger,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(flatten_on_kill_switch=True),
        )
        broker = _open_broker_with_btc_position(bar_ms)
        bad_report = ReconciliationReport(
            decision_bar_ms=bar_ms,
            in_sync=False,
            equity_discrepancy=42.5,
            position_discrepancies={"BTCUSDT": 0.05},
            notes=("exchange position drift",),
        )
        ev_recon = guard.check_reconciliation(bad_report, broker=broker)
        assert ev_recon is not None
        assert ev_recon.reason == "reconciliation_mismatch"
        assert ev_recon.flattened is True
        assert broker.get_positions() == {}
        st = ledger.load_state()
        assert st is not None and st.kill_switch_active is True
        assert st.kill_switch_reason == "reconciliation_mismatch"


def test_kill_switch_restart_latch_blocks_until_explicit_operator_acknowledgment(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC))
    bar_ms = clock.now_ms()
    portfolio = _make_test_portfolio()
    db_path = tmp_path / "restart_latch.sqlite"

    with SQLiteAuditLedger(db_path) as ledger:
        ledger.initialize_or_load(
            mode="dry-run", portfolio_config=portfolio, initial_equity=10_000.0, now_ms=bar_ms
        )
        guard = KillSwitchGuard(
            ledger=ledger,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(flatten_on_kill_switch=False),
        )
        guard.trigger(reason="stale_market_data", decision_bar_ms=bar_ms, details={"lag_ms": 90000})

    # Reopen ledger in fresh process -> must refuse to resume
    with SQLiteAuditLedger(db_path) as reopened:
        guard2 = KillSwitchGuard(
            ledger=reopened,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(),
        )
        with pytest.raises(KillSwitchActiveError, match="stale_market_data"):
            guard2.enforce_startup_latch()

        # Blank operator note rejected
        with pytest.raises(ValueError, match="operator_note"):
            acknowledge_kill_switch(reopened, clock=clock, operator_note="   ")

        # Explicit operator acknowledgment clears latch cleanly
        clock.advance(120.0)
        cleared = acknowledge_kill_switch(
            reopened,
            clock=clock,
            operator_note="inspected feed latency and verified Binance connectivity",
        )
        assert cleared.kill_switch_active is False
        assert cleared.kill_switch_reason is None

        guard3 = KillSwitchGuard(
            ledger=reopened,
            clock=clock,
            mode="dry-run",
            portfolio_name=portfolio.name,
            config=KillSwitchConfig(),
        )
        guard3.enforce_startup_latch()  # Now succeeds cleanly!


class _OpsFakeExchange:
    """Minimal public Binance USD-M + Webhook sink behind outer HttpTransport/MarketStream seams."""

    def __init__(
        self,
        *,
        start_ms: int,
        hours: int,
        price_override: dict[tuple[str, int], float] | None = None,
        fail_webhooks: bool = False,
        drifts: Mapping[str, float] | None = None,
    ) -> None:
        self.start_ms = start_ms
        self.hours = hours
        self.fail_webhooks = fail_webhooks
        self.webhook_payloads: list[dict[str, Any]] = []
        self.symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
        base_prices = {"BTCUSDT": 100.0, "ETHUSDT": 50.0, "SOLUSDT": 25.0, "XRPUSDT": 10.0}
        resolved_drifts = (
            dict(drifts)
            if drifts is not None
            else {"BTCUSDT": 0.004, "ETHUSDT": 0.002, "SOLUSDT": -0.002, "XRPUSDT": -0.004}
        )
        overrides = price_override or {}
        hour_ms = 3_600_000

        self.klines: dict[str, list[dict[str, Any]]] = {}
        for sym in self.symbols:
            rows: list[dict[str, Any]] = []
            for h in range(hours):
                open_ms = start_ms + h * hour_ms
                dec_ms = open_ms + hour_ms
                px = overrides.get((sym, h), base_prices[sym] * math.exp(resolved_drifts[sym] * h))
                rows.append(
                    {
                        "open_time_ms": open_ms,
                        "close_time_ms": dec_ms - 1,
                        "decision_bar_ms": dec_ms,
                        "open": px,
                        "high": px * 1.002,
                        "low": px * 0.998,
                        "close": px,
                        "volume": 50_000.0,
                        "quote_volume": 50_000.0 * px,
                        "trade_count": 200,
                        "taker_buy_volume": 25_000.0,
                        "taker_buy_quote_volume": 25_000.0 * px,
                    }
                )
            self.klines[sym] = rows

    def make_stream_events(
        self,
        bar_indices: Sequence[int],
        *,
        event_time_overrides: Mapping[int, int] | None = None,
    ) -> list[MarketStreamEvent]:
        events: list[MarketStreamEvent] = []
        overrides = event_time_overrides or {}
        for h in bar_indices:
            for sym in self.symbols:
                row = self.klines[sym][h]
                ev_time = overrides.get(h, row["decision_bar_ms"])
                events.append(
                    BookTickerEvent(
                        symbol=sym,
                        bid_price=row["close"],
                        ask_price=row["close"],
                        event_time_ms=ev_time,
                    )
                )
                events.append(
                    MarkPriceEvent(
                        symbol=sym,
                        mark_price=row["close"],
                        index_price=row["close"],
                        funding_rate=0.0,
                        next_funding_time_ms=row["decision_bar_ms"] + 3_600_000,
                        event_time_ms=ev_time,
                    )
                )
                events.append(
                    ClosedKlineEvent(
                        symbol=sym,
                        open_time_ms=row["open_time_ms"],
                        close_time_ms=row["close_time_ms"],
                        decision_bar_ms=row["decision_bar_ms"],
                        open=row["open"],
                        high=row["high"],
                        low=row["low"],
                        close=row["close"],
                        volume=row["volume"],
                        quote_volume=row["quote_volume"],
                        trade_count=row["trade_count"],
                        taker_buy_volume=row["taker_buy_volume"],
                        taker_buy_quote_volume=row["taker_buy_quote_volume"],
                        event_time_ms=ev_time,
                    )
                )
        return events

    def handle_http(self, req: HttpRequest) -> HttpResponse:
        if req.url.startswith("https://hooks.example.com/"):
            if self.fail_webhooks:
                raise HttpTransportError("simulated webhook outage")
            self.webhook_payloads.append(json.loads((req.body or b"{}").decode("utf-8")))
            return HttpResponse(status_code=200, headers={}, body=b'{"ok":true}', url=req.url)

        body: Any
        if req.url.endswith("/fapi/v1/fundingInfo"):
            body = [{"symbol": sym, "fundingIntervalHours": 8} for sym in self.symbols]
        elif req.url.endswith("/fapi/v1/exchangeInfo"):
            body = {
                "symbols": [
                    {
                        "symbol": sym,
                        "pair": sym,
                        "contractType": "PERPETUAL",
                        "status": "TRADING",
                        "baseAsset": sym.removesuffix("USDT"),
                        "quoteAsset": "USDT",
                        "marginAsset": "USDT",
                        "onboardDate": 0,
                        "deliveryDate": 4_133_404_800_000,
                        "pricePrecision": 2,
                        "quantityPrecision": 3,
                        "maintMarginPercent": "2.5",
                        "requiredMarginPercent": "5.0",
                        "filters": [
                            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                            {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                        ],
                    }
                    for sym in self.symbols
                ]
            }
        elif req.url.endswith("/fapi/v1/leverageBracket"):
            body = [
                {
                    "symbol": sym,
                    "brackets": [
                        {
                            "bracket": 1,
                            "initialLeverage": 20,
                            "notionalFloor": 0.0,
                            "notionalCap": 500_000.0,
                            "maintMarginRatio": 0.005,
                            "cum": 0.0,
                        }
                    ],
                }
                for sym in self.symbols
            ]
        elif (
            req.url.endswith("/fapi/v1/klines")
            or req.url.endswith("/fapi/v1/markPriceKlines")
            or req.url.endswith("/fapi/v1/indexPriceKlines")
            or req.url.endswith("/fapi/v1/premiumIndexKlines")
        ):
            sym = req.params.get("symbol") or req.params.get("pair") or ""
            start_t = int(req.params.get("startTime", "0"))
            end_t = int(req.params.get("endTime", str(10**18)))
            is_prem = req.url.endswith("/fapi/v1/premiumIndexKlines")
            out: list[list[Any]] = []
            for r in self.klines.get(sym, []):
                if start_t <= r["open_time_ms"] <= end_t:
                    o, h, lo, c = (
                        (0.0, 0.0, 0.0, 0.0)
                        if is_prem
                        else (r["open"], r["high"], r["low"], r["close"])
                    )
                    out.append(
                        [
                            r["open_time_ms"],
                            repr(o),
                            repr(h),
                            repr(lo),
                            repr(c),
                            repr(r["volume"]),
                            r["close_time_ms"],
                            repr(r["quote_volume"]),
                            r["trade_count"],
                            repr(r["taker_buy_volume"]),
                            repr(r["taker_buy_quote_volume"]),
                            "0",
                        ]
                    )
            body = out
        elif req.url.endswith("/fapi/v1/fundingRate"):
            body = []
        else:
            raise AssertionError(f"Unexpected URL: {req.url}")

        return HttpResponse(
            status_code=200,
            headers={"Content-Type": "application/json"},
            body=json.dumps(body).encode("utf-8"),
            url=req.url,
        )


def test_run_dry_run_end_to_end_drawdown_brake_kill_switch_and_restart_block(
    tmp_path: Path,
) -> None:
    start_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    # Strong drifts keep 24h momentum long BTC/ETH and short SOL/XRP across bar 28 pullback:
    # bar 28 causes ~18% drawdown (15% brake); bar 29 causes ~35% drawdown (>=25% Kill-Switch).
    drifts = {"BTCUSDT": 0.015, "ETHUSDT": 0.008, "SOLUSDT": -0.008, "XRPUSDT": -0.015}
    overrides: dict[tuple[str, int], float] = {}
    for h in (28,):
        overrides[("BTCUSDT", h)] = 132.0
        overrides[("ETHUSDT", h)] = 56.0
        overrides[("SOLUSDT", h)] = 22.3
        overrides[("XRPUSDT", h)] = 7.4
    for h in (29, 30, 31):
        overrides[("BTCUSDT", h)] = 95.0
        overrides[("ETHUSDT", h)] = 42.0
        overrides[("SOLUSDT", h)] = 29.0
        overrides[("XRPUSDT", h)] = 10.2

    exchange = _OpsFakeExchange(
        start_ms=start_ms, hours=32, price_override=overrides, drifts=drifts
    )
    portfolio = FactorPortfolioConfig(
        name="dd_kill_portfolio",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.8,
            max_gross_leverage=2.0,
            max_single_exposure=0.5,
            no_trade_band=0.01,
            target_annual_volatility=None,
            drawdown_half_threshold=0.15,
            drawdown_kill_threshold=0.25,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )
    ledger_path = tmp_path / "dd_kill.sqlite"
    log_buf = io.StringIO()
    clock = ManualClock(datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
    http = InMemoryHttpTransport(exchange.handle_http)
    stream = InMemoryMarketStream(exchange.make_stream_events(list(range(32))))

    result = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            cost_model=CostModelConfig(
                taker_fee_rate=0.0, base_slippage_bps=0.0, cost_multiplier=0.0
            ),
            symbols=exchange.symbols,
            warmup_bars=0,
            kill_switch=KillSwitchConfig(flatten_on_kill_switch=True),
            webhook=WebhookConfig(provider="generic", url="https://hooks.example.com/alerts"),
        ),
        http=http,
        clock=clock,
        market_stream=stream,
        log_stream=log_buf,
    )

    assert result.status.kill_switch_active is True
    assert result.status.kill_switch_reason == "hard_drawdown"
    assert result.status.positions == ()
    # Stopped before processing trailing bars 30..31 once Kill-Switch latched at bar 29
    assert result.processed_bars < 32
    events_sent = [p["event"] for p in exchange.webhook_payloads]
    assert "rebalance_summary" in events_sent
    assert "drawdown_brake_active" in events_sent
    assert "kill_switch_triggered" in events_sent

    # Restart without operator reset MUST refuse to resume and place zero fills
    fills_before_restart = result.status.total_fill_count
    stream_restart = InMemoryMarketStream(exchange.make_stream_events([30, 31]))
    with pytest.raises(KillSwitchActiveError, match="hard_drawdown"):
        run_dry_run(
            portfolio,
            DryRunConfig(
                ledger_path=ledger_path,
                initial_equity=10_000.0,
                symbols=exchange.symbols,
                warmup_bars=0,
            ),
            http=http,
            clock=clock,
            market_stream=stream_restart,
        )
    with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
        assert ledger.build_status_snapshot().total_fill_count == fills_before_restart

    # Explicit operator acknowledgment via CLI clears latch and permits resumption
    portfolio_path = tmp_path / "portfolio.json"
    portfolio_path.write_text(portfolio.to_json(), encoding="utf-8")
    out = io.StringIO()
    err = io.StringIO()
    ack_code = run_cli(
        [
            "status",
            "--ledger",
            str(ledger_path),
            "--ack-kill-switch",
            "reviewed 25% drawdown event and re-approved capital",
            "--rebaseline-peak-equity",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=http),
        stdout=out,
        stderr=err,
    )
    assert ack_code == 0, err.getvalue()
    ack_payload = json.loads(out.getvalue())
    assert ack_payload["kill_switch_active"] is False

    # Now trading resumes cleanly
    stream_resumed = InMemoryMarketStream(exchange.make_stream_events([30, 31]))
    resumed = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=28,
        ),
        http=http,
        clock=clock,
        market_stream=stream_resumed,
    )
    assert resumed.processed_bars == 2
    assert resumed.status.kill_switch_active is False


def test_run_dry_run_triggers_kill_switch_on_stale_market_data_and_isolates_webhook_outage(
    tmp_path: Path,
) -> None:
    start_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _OpsFakeExchange(start_ms=start_ms, hours=30, fail_webhooks=True)
    portfolio = _make_test_portfolio()
    ledger_path = tmp_path / "stale.sqlite"
    log_buf = io.StringIO()
    # Clock starts at bar 27 close + 75 seconds while stream events carry bar 27 close time
    bar27_ms = start_ms + 28 * 3_600_000
    clock = ManualClock(datetime.fromtimestamp((bar27_ms + 75_000) / 1000.0, tz=UTC))
    http = InMemoryHttpTransport(exchange.handle_http)

    # First run 28 fresh bars (bars 0..27) where clock matches bar27_ms -> opens positions
    fresh_clock = ManualClock(datetime.fromtimestamp(bar27_ms / 1000.0, tz=UTC))
    res1 = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=0,
            webhook=WebhookConfig(provider="discord", url="https://hooks.example.com/down"),
        ),
        http=http,
        clock=fresh_clock,
        market_stream=InMemoryMarketStream(exchange.make_stream_events(list(range(28)))),
        log_stream=log_buf,
    )
    # Webhook outage did NOT break the trading loop!
    assert res1.processed_bars == 28
    assert len(res1.status.positions) > 0
    assert "webhook_delivery_failed" in log_buf.getvalue()

    # Now advance clock by 75 seconds while bar 28 arrives with stale event_time_ms == bar27_ms
    class _StaleAdvancingStream(InMemoryMarketStream):
        def __init__(self, events: Sequence[MarketStreamEvent], target_clock: ManualClock) -> None:
            super().__init__(events)
            self._target_clock = target_clock
            self._advanced = False

        def next_event(self, *, timeout_seconds: float | None = None) -> MarketStreamEvent | None:
            if not self._advanced:
                self._advanced = True
                self._target_clock.advance(75.0)
            return super().next_event(timeout_seconds=timeout_seconds)

    stale_stream = _StaleAdvancingStream(
        exchange.make_stream_events([28], event_time_overrides={28: bar27_ms}),
        fresh_clock,
    )
    res2 = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=28,
            kill_switch=KillSwitchConfig(
                stale_feed_threshold_ms=60_000, flatten_on_kill_switch=True
            ),
            webhook=WebhookConfig(provider="discord", url="https://hooks.example.com/down"),
        ),
        http=http,
        clock=fresh_clock,
        market_stream=stale_stream,
        log_stream=log_buf,
    )
    assert res2.status.kill_switch_active is True
    assert res2.status.kill_switch_reason == "stale_market_data"
    assert res2.status.positions == ()
    del clock


def test_dry_run_session_triggers_kill_switch_on_order_failures_and_recon_mismatch_via_broker_seam(
    tmp_path: Path,
) -> None:
    import numpy as np

    class _FaultInjectingBroker(DryRunBroker):
        """Test Broker at the unified Broker seam injecting order errors or recon mismatch."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_rebalance_orders = False
            self.force_recon_mismatch = False

        def execute_target_exposures(
            self,
            decision_bar_ms: int,
            target_exposures: Mapping[str, float],
            *,
            force_flatten_symbols: Collection[str] = (),
            reason: FillReason = "rebalance",
        ) -> RebalanceResult:
            if self.fail_rebalance_orders and reason == "rebalance":
                raise ExecutionError("simulated exchange order rejection")
            return super().execute_target_exposures(
                decision_bar_ms,
                target_exposures,
                force_flatten_symbols=force_flatten_symbols,
                reason=reason,
            )

        def reconcile(self) -> ReconciliationReport:
            if self.force_recon_mismatch:
                return ReconciliationReport(
                    decision_bar_ms=self._decision_bar_ms,
                    in_sync=False,
                    equity_discrepancy=100.0,
                    position_discrepancies={"BTCUSDT": 0.1},
                    notes=("simulated exchange position drift",),
                )
            return super().reconcile()

    portfolio = FactorPortfolioConfig(
        name="broker_seam_fault_test",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.5,
            no_trade_band=0.01,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=1,
    )
    symbols = ("BTCUSDT", "ETHUSDT")
    specs = {sym: _make_test_spec(sym) for sym in symbols}
    hour_ms = 3_600_000
    base_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)

    def _make_snapshot(bar_idx: int) -> DecisionBarSnapshot:
        n_bars = bar_idx + 1
        bars_arr = np.array([base_ms + (i + 1) * hour_ms for i in range(n_bars)], dtype=np.int64)
        btc = np.array([100.0 + i * 0.5 for i in range(n_bars)], dtype=np.float64)
        eth = np.array([50.0 - i * 0.2 for i in range(n_bars)], dtype=np.float64)
        close_mat = np.column_stack([btc, eth])
        panel = FactorPanel(
            decision_bars_ms=bars_arr,
            symbols=symbols,
            fields={"close": close_mat},
            universe_mask=np.ones((n_bars, 2), dtype=bool),
        )
        bar_ms = int(bars_arr[-1])
        mstates = {
            "BTCUSDT": BarMarketState(
                decision_bar_ms=bar_ms,
                open_time_ms=bar_ms - hour_ms,
                close=float(btc[-1]),
                high=float(btc[-1]),
                low=float(btc[-1]),
                quote_volume=1_000_000.0,
                mark_close=float(btc[-1]),
                mark_high=float(btc[-1]),
                mark_low=float(btc[-1]),
            ),
            "ETHUSDT": BarMarketState(
                decision_bar_ms=bar_ms,
                open_time_ms=bar_ms - hour_ms,
                close=float(eth[-1]),
                high=float(eth[-1]),
                low=float(eth[-1]),
                quote_volume=1_000_000.0,
                mark_close=float(eth[-1]),
                mark_high=float(eth[-1]),
                mark_low=float(eth[-1]),
            ),
        }
        return DecisionBarSnapshot(
            decision_bar_ms=bar_ms,
            panel=panel,
            market_states=mstates,
            funding_settlements=(),
            book_tickers={},
            event_received_at_ms=bar_ms,
        )

    # Case 1: 3 consecutive order failures trigger Kill-Switch
    clock1 = ManualClock(datetime(2026, 1, 1, 16, 0, tzinfo=UTC))
    broker1 = _FaultInjectingBroker(specs=specs)
    broker1.fail_rebalance_orders = True
    with SQLiteAuditLedger(tmp_path / "order_fail.sqlite") as ledger1:
        session1 = DryRunSession(
            portfolio_config=portfolio,
            broker=broker1,
            ledger=ledger1,
            clock=clock1,
            initial_equity=10_000.0,
            kill_switch_config=KillSwitchConfig(
                max_consecutive_order_failures=3, flatten_on_kill_switch=False
            ),
        )
        for idx in (25, 26, 27):
            snap = _make_snapshot(idx)
            clock1.set_time(datetime.fromtimestamp(snap.decision_bar_ms / 1000.0, tz=UTC))
            report = session1.process_decision_bar(snap)
            if idx < 27:
                assert report.kill_switch_triggered is False
            else:
                assert report.kill_switch_triggered is True
        st1 = ledger1.load_state()
        assert st1 is not None and st1.kill_switch_active is True
        assert st1.kill_switch_reason == "consecutive_order_failures"

    # Case 2: reconciliation mismatch triggers Kill-Switch and flattens open positions
    clock2 = ManualClock(datetime(2026, 1, 1, 16, 0, tzinfo=UTC))
    broker2 = _FaultInjectingBroker(specs=specs)
    with SQLiteAuditLedger(tmp_path / "recon_fail.sqlite") as ledger2:
        session2 = DryRunSession(
            portfolio_config=portfolio,
            broker=broker2,
            ledger=ledger2,
            clock=clock2,
            initial_equity=10_000.0,
            kill_switch_config=KillSwitchConfig(flatten_on_kill_switch=True),
        )
        # First bar opens positions normally
        snap_ok = _make_snapshot(25)
        clock2.set_time(datetime.fromtimestamp(snap_ok.decision_bar_ms / 1000.0, tz=UTC))
        rep_ok = session2.process_decision_bar(snap_ok)
        assert rep_ok.kill_switch_triggered is False
        assert len(broker2.get_positions()) > 0

        # Next bar reconciliation fails -> Kill-Switch triggers and flattens
        broker2.force_recon_mismatch = True
        snap_bad = _make_snapshot(26)
        clock2.set_time(datetime.fromtimestamp(snap_bad.decision_bar_ms / 1000.0, tz=UTC))
        rep_bad = session2.process_decision_bar(snap_bad)
        assert rep_bad.kill_switch_triggered is True
        assert broker2.get_positions() == {}
        st2 = ledger2.load_state()
        assert st2 is not None and st2.kill_switch_active is True
        assert st2.kill_switch_reason == "reconciliation_mismatch"


def test_cli_trade_supports_env_var_config_webhook_and_graceful_shutdown_controller(
    tmp_path: Path,
) -> None:
    # Verify GracefulShutdownController installs and restores signal handlers cleanly
    prev_int = signal.getsignal(signal.SIGINT)
    with GracefulShutdownController() as controller:
        assert controller.is_stop_requested() is False
        controller.request_stop("SIGTERM")
        assert controller.is_stop_requested() is True
        assert controller.signal_name == "SIGTERM"
    assert signal.getsignal(signal.SIGINT) == prev_int

    # Verify CLI trade reads ALPHAGPT_* env vars from RuntimeContext.environ
    start_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _OpsFakeExchange(start_ms=start_ms, hours=28)
    ledger_path = tmp_path / "env_trade.sqlite"
    clock = ManualClock(datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
    http = InMemoryHttpTransport(exchange.handle_http)
    stream = InMemoryMarketStream(exchange.make_stream_events(list(range(28))))

    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(
        ["trade", "--warmup-bars", "0", "--json"],
        context=RuntimeContext(
            clock=clock,
            http=http,
            market_stream=stream,
            environ={
                "ALPHAGPT_MODE": "dry-run",
                "ALPHAGPT_LEDGER_PATH": str(ledger_path),
                "ALPHAGPT_SEED_FACTORS": "momentum_24h",
                "ALPHAGPT_SYMBOLS": ",".join(exchange.symbols),
                "ALPHAGPT_WEBHOOK_PROVIDER": "generic",
                "ALPHAGPT_WEBHOOK_URL": "https://hooks.example.com/env",
                "ALPHAGPT_LOG_JSON": "true",
            },
        ),
        stdout=out,
        stderr=err,
    )
    assert code == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["processed_bars"] == 28
    assert len(exchange.webhook_payloads) >= 1
    assert any(p["event"] == "rebalance_summary" for p in exchange.webhook_payloads)
    # Structured JSON log lines emitted on stderr when ALPHAGPT_LOG_JSON=true
    log_lines = [json.loads(line) for line in err.getvalue().splitlines() if line.strip()]
    assert any(rec["event"] == "rebalance_completed" for rec in log_lines)


def test_dockerfile_and_dockerignore_enforce_pure_cpu_non_root_runtime_and_healthcheck() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    dockerfile = repo_root / "Dockerfile"
    dockerignore = repo_root / ".dockerignore"

    assert dockerfile.is_file(), "Root Dockerfile is required for pure-CPU container delivery"
    assert dockerignore.is_file(), "Root .dockerignore is required for minimal build context"

    df_text = dockerfile.read_text(encoding="utf-8")
    df_lower = df_text.lower()
    assert "python:3.13-slim" in df_lower
    assert "user " in df_lower and "user root\n" not in df_lower.splitlines()[-1]
    assert "healthcheck" in df_lower
    assert "health" in df_lower and "--json" in df_lower
    assert "stopsignal sigterm" in df_lower
    assert 'entrypoint ["python", "-m", "alphagpt_binance"]' in df_lower
    assert "/state" in df_text and "/data" in df_text

    # Pure-CPU ADR-0002 & official upstream source checks
    for forbidden in ("[research]", "torch", "cuda", "nvidia", "tsinghua", "aliyun", "mirror"):
        assert forbidden not in df_lower, f"Forbidden token in Dockerfile: {forbidden}"

    di_lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_ignore in (".git", ".venv", "data", "artifacts", ".runtime", "state", "*.sqlite*"):
        assert any(required_ignore in entry for entry in di_lines), (
            f"Missing .dockerignore pattern for {required_ignore}"
        )


def test_graceful_signal_shutdown_checkpoints_sqlite_cleanly_in_subprocess(
    tmp_path: Path,
) -> None:
    """Verify a real Python subprocess traps termination signal, checkpoints SQLite, and exits 0."""
    # Start a local loopback HTTP server returning minimal public Binance USD-M responses
    hour_ms = 3_600_000
    now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
    latest_closed_ms = (now_ms // hour_ms) * hour_ms
    start_ms = latest_closed_ms - 32 * hour_ms
    exchange = _OpsFakeExchange(start_ms=start_ms, hours=32)

    class _BinanceHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            from urllib.parse import parse_qsl, urlsplit

            parts = urlsplit(self.path)
            params = dict(parse_qsl(parts.query))
            url = f"http://127.0.0.1{parts.path}"
            if parts.path.endswith("/fapi/v1/ticker/bookTicker"):
                live_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
                rows = [
                    {
                        "symbol": sym,
                        "bidPrice": "100.0",
                        "bidQty": "10.0",
                        "askPrice": "100.1",
                        "askQty": "10.0",
                        "time": live_ms,
                    }
                    for sym in exchange.symbols
                ]
                resp = HttpResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps(rows).encode("utf-8"),
                    url=url,
                )
            elif parts.path.endswith("/fapi/v1/premiumIndex"):
                live_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
                rows = [
                    {
                        "symbol": sym,
                        "markPrice": "100.05",
                        "indexPrice": "100.0",
                        "lastFundingRate": "0.0001",
                        "nextFundingTime": latest_closed_ms + hour_ms,
                        "time": live_ms,
                    }
                    for sym in exchange.symbols
                ]
                resp = HttpResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps(rows).encode("utf-8"),
                    url=url,
                )
            else:
                resp = exchange.handle_http(HttpRequest(method="GET", url=url, params=params))
            self.send_response(resp.status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp.body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BinanceHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    ledger_path = tmp_path / "sig_shutdown.sqlite"
    ready_file = tmp_path / "ready.flag"
    script = (
        "import os, pathlib, sys\n"
        "from alphagpt_binance.data.models import DataEndpoints\n"
        "from alphagpt_binance.execution import DryRunConfig, run_dry_run\n"
        "from alphagpt_binance.factors import get_seed_factor\n"
        "from alphagpt_binance.portfolio import FactorPortfolioConfig, FactorWeight\n"
        "from alphagpt_binance.runtime import HttpxTransport, SystemClock\n"
        "cfg = FactorPortfolioConfig(\n"
        "    name='signal_test',\n"
        "    factors=(FactorWeight(factor=get_seed_factor('momentum_24h'), weight=1.0),),\n"
        ")\n"
        "ready = pathlib.Path(sys.argv[2])\n"
        "with HttpxTransport(trust_env=False) as http:\n"
        "    run_dry_run(\n"
        "        cfg,\n"
        "        DryRunConfig(\n"
        "            ledger_path=pathlib.Path(sys.argv[1]),\n"
        "            symbols=('BTCUSDT','ETHUSDT','SOLUSDT','XRPUSDT'),\n"
        "            endpoints=DataEndpoints(rest_base_url=sys.argv[3]),\n"
        "            warmup_bars=26,\n"
        "            poll_interval_seconds=0.2,\n"
        "            once=False,\n"
        "        ),\n"
        "        http=http,\n"
        "        clock=SystemClock(),\n"
        "        on_bar=lambda _rep: ready.write_text('ok', encoding='utf-8'),\n"
        "        log_stream=sys.stderr,\n"
        "        install_signal_handlers=True,\n"
        "    )\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(ledger_path),
            str(ready_file),
            f"http://127.0.0.1:{port}",
        ],
        **popen_kwargs,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_file.exists() and time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        assert ready_file.exists(), f"Subprocess failed before ready: {proc.communicate(timeout=5)}"

        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGTERM)

        stdout_text, stderr_text = proc.communicate(timeout=10.0)
        assert proc.returncode == 0, f"stdout={stdout_text}\nstderr={stderr_text}"
        assert "shutdown_completed" in stderr_text
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Confirm SQLite ledger passes integrity_check and has persisted the processed Decision Bar.
    with sqlite3.connect(str(ledger_path)) as conn:
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()
        assert integrity is not None and integrity[0] == "ok"
    with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
        status = ledger.build_status_snapshot()
        assert status.total_decision_bars >= 1


def test_stale_feed_kill_switch_triggers_on_stream_silence_and_overdue_rest_bar(
    tmp_path: Path,
) -> None:
    """Proves >60s of stream silence (None timeouts) or overdue REST bar triggers Kill-Switch."""
    hour_ms = 3_600_000
    start_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _OpsFakeExchange(start_ms=start_ms, hours=32)
    portfolio = _make_test_portfolio()
    http = InMemoryHttpTransport(exchange.handle_http)

    # Case 1: Stream goes silent for >60s (returns None timeouts while staying open, NOT EOF).
    bar27_ms = start_ms + 28 * hour_ms
    clock_stream = ManualClock(datetime.fromtimestamp(bar27_ms / 1000.0, tz=UTC))

    class _SilentAfterEventsStream(InMemoryMarketStream):
        def __init__(self, events: Sequence[MarketStreamEvent], target_clock: ManualClock) -> None:
            super().__init__(events, stay_open=True)
            self._target_clock = target_clock

        def next_event(self, *, timeout_seconds: float | None = None) -> MarketStreamEvent | None:
            ev = super().next_event(timeout_seconds=timeout_seconds)
            if ev is None and not self._closed:
                # Advance simulated clock on every poll timeout until >60s silence elapses!
                self._target_clock.advance(timeout_seconds or 10.0)
            return ev

    silent_stream = _SilentAfterEventsStream(
        exchange.make_stream_events(list(range(28))),
        clock_stream,
    )
    ledger_stream_path = tmp_path / "stale_silence.sqlite"
    res_stream = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_stream_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=0,
            poll_interval_seconds=20.0,
            kill_switch=KillSwitchConfig(
                stale_feed_threshold_ms=60_000,
                flatten_on_kill_switch=True,
            ),
            webhook=WebhookConfig(provider="generic", url="https://hooks.example.com/alerts"),
        ),
        http=http,
        clock=clock_stream,
        market_stream=silent_stream,
    )
    assert res_stream.processed_bars == 28
    assert res_stream.status.kill_switch_active is True
    assert res_stream.status.kill_switch_reason == "stale_market_data"
    assert res_stream.status.positions == ()

    # Case 2: REST polling mode where closed bar 30 never arrives for >60s -> overdue Kill-Switch!
    bar29_ms = start_ms + 29 * hour_ms
    clock_rest = ManualClock(datetime.fromtimestamp((bar29_ms + 5_000) / 1000.0, tz=UTC))
    # Exchange only serves klines up to bar 29 (index 28); bar 30 (index 29) is withheld!
    exchange_missing = _OpsFakeExchange(start_ms=start_ms, hours=29)

    def _rest_handler(req: HttpRequest) -> HttpResponse:
        if req.url.endswith("/fapi/v1/ticker/bookTicker"):
            rows = [
                {
                    "symbol": sym,
                    "bidPrice": "100.0",
                    "bidQty": "10.0",
                    "askPrice": "100.1",
                    "askQty": "10.0",
                    "time": bar29_ms,
                }
                for sym in exchange_missing.symbols
            ]
            return HttpResponse(
                status_code=200,
                headers={"Content-Type": "application/json"},
                body=json.dumps(rows).encode("utf-8"),
                url=req.url,
            )
        if req.url.endswith("/fapi/v1/premiumIndex"):
            rows = [
                {
                    "symbol": sym,
                    "markPrice": "100.05",
                    "indexPrice": "100.0",
                    "lastFundingRate": "0.0001",
                    "nextFundingTime": bar29_ms + hour_ms,
                    "time": bar29_ms,
                }
                for sym in exchange_missing.symbols
            ]
            return HttpResponse(
                status_code=200,
                headers={"Content-Type": "application/json"},
                body=json.dumps(rows).encode("utf-8"),
                url=req.url,
            )
        return exchange_missing.handle_http(req)

    ledger_rest_path = tmp_path / "stale_rest_overdue.sqlite"
    res_rest = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_rest_path,
            initial_equity=10_000.0,
            symbols=exchange_missing.symbols,
            warmup_bars=28,
            poll_interval_seconds=25.0,
            once=False,
            kill_switch=KillSwitchConfig(
                stale_feed_threshold_ms=60_000,
                flatten_on_kill_switch=True,
            ),
            webhook=WebhookConfig(provider="generic", url="https://hooks.example.com/alerts"),
        ),
        http=InMemoryHttpTransport(_rest_handler),
        clock=clock_rest,
    )
    assert res_rest.processed_bars == 1
    assert res_rest.status.kill_switch_active is True
    assert res_rest.status.kill_switch_reason == "stale_market_data"
    assert res_rest.status.positions == ()
