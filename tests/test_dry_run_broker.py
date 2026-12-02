"""Behavior tests for DryRunBroker, SQLite audit ledger, public Mainnet feed, and status CLI."""

from __future__ import annotations

import io
import json
import math
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data import (
    ContractSpec,
    DataEndpoints,
    MarginBracket,
    ParquetMarketStore,
    UniverseConfig,
    fetch_book_tickers,
    fetch_premium_index,
)
from alphagpt_binance.execution import (
    BacktestBroker,
    BacktestBrokerConfig,
    BacktestConfig,
    BarMarketState,
    Broker,
    CostModelConfig,
    DecisionBarCommit,
    DryRunBroker,
    DryRunBrokerConfig,
    DryRunConfig,
    FundingSettlementInput,
    SQLiteAuditLedger,
    run_backtest,
    run_dry_run,
)
from alphagpt_binance.factors import FactorSpec, get_seed_factor, parse_factor
from alphagpt_binance.portfolio import (
    FactorPortfolioConfig,
    FactorPortfolioEngine,
    FactorWeight,
    MacroOffsetConfig,
    RiskEnvelopeConfig,
)
from alphagpt_binance.runtime import (
    BookTickerEvent,
    ClosedKlineEvent,
    HttpRequest,
    HttpResponse,
    InMemoryHttpTransport,
    InMemoryMarketStream,
    ManualClock,
    MarketStream,
    MarketStreamEvent,
    MarkPriceEvent,
    parse_binance_stream_message,
)

HOUR_MS = 3_600_000


def _json_response(payload: Any, *, url: str, status_code: int = 200) -> HttpResponse:
    return HttpResponse(
        status_code=status_code,
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
        url=url,
    )


def test_in_memory_market_stream_implements_outer_seam_protocol() -> None:
    events: list[MarketStreamEvent] = [
        BookTickerEvent(
            symbol="BTCUSDT",
            bid_price=60_000.0,
            ask_price=60_005.0,
            event_time_ms=HOUR_MS,
        ),
        MarkPriceEvent(
            symbol="BTCUSDT",
            mark_price=60_002.5,
            index_price=60_001.0,
            funding_rate=0.0001,
            next_funding_time_ms=8 * HOUR_MS,
            event_time_ms=HOUR_MS,
        ),
        ClosedKlineEvent(
            symbol="BTCUSDT",
            open_time_ms=0,
            close_time_ms=HOUR_MS - 1,
            decision_bar_ms=HOUR_MS,
            open=59_500.0,
            high=60_200.0,
            low=59_400.0,
            close=60_002.0,
            volume=100.0,
            quote_volume=6_000_000.0,
            trade_count=500,
            taker_buy_volume=55.0,
            taker_buy_quote_volume=3_300_000.0,
            event_time_ms=HOUR_MS,
        ),
    ]
    stream = InMemoryMarketStream(events)
    assert isinstance(stream, MarketStream)

    stream.subscribe(["btcusdt", "ETHUSDT"])
    assert stream.subscribed_symbols == ("BTCUSDT", "ETHUSDT")
    assert stream.next_event() == events[0]
    assert stream.next_event() == events[1]
    assert stream.next_event() == events[2]
    assert stream.next_event() is None

    stream.close()
    assert stream.closed is True


def test_parse_binance_stream_message_decodes_closed_kline_mark_and_bbo() -> None:
    open_kline_msg = {
        "stream": "btcusdt@kline_1h",
        "data": {
            "e": "kline",
            "E": HOUR_MS - 10_000,
            "s": "BTCUSDT",
            "k": {
                "t": 0,
                "T": HOUR_MS - 1,
                "s": "BTCUSDT",
                "i": "1h",
                "o": "100.0",
                "h": "105.0",
                "l": "99.0",
                "c": "102.0",
                "v": "50.0",
                "q": "5000.0",
                "n": 100,
                "V": "25.0",
                "Q": "2500.0",
                "x": False,
            },
        },
    }
    assert parse_binance_stream_message(open_kline_msg) is None

    closed_kline_msg = json.loads(json.dumps(open_kline_msg))
    closed_kline_msg["data"]["E"] = HOUR_MS
    closed_kline_msg["data"]["k"]["x"] = True
    parsed_kline = parse_binance_stream_message(closed_kline_msg)
    assert isinstance(parsed_kline, ClosedKlineEvent)
    assert parsed_kline.symbol == "BTCUSDT"
    assert parsed_kline.decision_bar_ms == HOUR_MS
    assert parsed_kline.close == 102.0

    bbo_msg = {
        "stream": "btcusdt@bookTicker",
        "data": {
            "e": "bookTicker",
            "E": HOUR_MS + 100,
            "s": "btcusdt",
            "b": "101.9",
            "B": "5.0",
            "a": "102.1",
            "A": "4.0",
        },
    }
    parsed_bbo = parse_binance_stream_message(bbo_msg)
    assert isinstance(parsed_bbo, BookTickerEvent)
    assert parsed_bbo.symbol == "BTCUSDT"
    assert parsed_bbo.bid_price == 101.9
    assert parsed_bbo.ask_price == 102.1

    mark_msg = {
        "stream": "btcusdt@markPrice@1s",
        "data": {
            "e": "markPriceUpdate",
            "E": HOUR_MS + 200,
            "s": "BTCUSDT",
            "p": "102.05",
            "i": "102.00",
            "r": "0.00015",
            "T": 8 * HOUR_MS,
        },
    }
    parsed_mark = parse_binance_stream_message(mark_msg)
    assert isinstance(parsed_mark, MarkPriceEvent)
    assert parsed_mark.symbol == "BTCUSDT"
    assert parsed_mark.mark_price == 102.05
    assert parsed_mark.funding_rate == 0.00015
    assert parsed_mark.next_funding_time_ms == 8 * HOUR_MS


def test_public_mainnet_rest_fetchers_parse_bbo_and_premium_without_auth_headers() -> None:
    def _handler(req: HttpRequest) -> HttpResponse:
        assert "X-MBX-APIKEY" not in req.headers
        assert "signature" not in req.params
        if req.url.endswith("/fapi/v1/ticker/bookTicker"):
            return _json_response(
                [
                    {
                        "symbol": "BTCUSDT",
                        "bidPrice": "60000.0",
                        "bidQty": "2.5",
                        "askPrice": "60001.5",
                        "askQty": "1.5",
                        "time": HOUR_MS + 10,
                    },
                    {
                        "symbol": "ETHUSDT",
                        "bidPrice": "3000.0",
                        "bidQty": "10.0",
                        "askPrice": "3000.5",
                        "askQty": "12.0",
                        "time": HOUR_MS + 11,
                    },
                ],
                url=req.url,
            )
        if req.url.endswith("/fapi/v1/premiumIndex"):
            return _json_response(
                [
                    {
                        "symbol": "BTCUSDT",
                        "markPrice": "60000.8",
                        "indexPrice": "60000.2",
                        "lastFundingRate": "0.0001",
                        "nextFundingTime": 8 * HOUR_MS,
                        "time": HOUR_MS + 20,
                    }
                ],
                url=req.url,
            )
        raise AssertionError(f"Unexpected URL: {req.url}")

    http = InMemoryHttpTransport(_handler)
    endpoints = DataEndpoints()

    tickers = fetch_book_tickers(http, endpoints, symbols=["BTCUSDT"])
    assert set(tickers.keys()) == {"BTCUSDT"}
    assert tickers["BTCUSDT"].bid_price == 60_000.0
    assert tickers["BTCUSDT"].ask_price == 60_001.5

    premium = fetch_premium_index(http, endpoints, symbols=["BTCUSDT"])
    assert set(premium.keys()) == {"BTCUSDT"}
    assert premium["BTCUSDT"].mark_price == 60_000.8
    assert premium["BTCUSDT"].last_funding_rate == 0.0001


def _spec(
    symbol: str,
    *,
    step_size: float = 0.001,
    min_qty: float = 0.001,
    min_notional: float = 5.0,
    funding_interval_hours: int = 8,
) -> ContractSpec:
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
        step_size=step_size,
        min_qty=min_qty,
        min_notional=min_notional,
        maint_margin_percent=2.5,
        required_margin_percent=5.0,
        funding_interval_hours=funding_interval_hours,
        metadata_source="test",
        synced_at_ms=0,
    )


def _bracket(symbol: str) -> MarginBracket:
    return MarginBracket(
        symbol=symbol,
        bracket=1,
        initial_leverage=20,
        notional_floor=0.0,
        notional_cap=500_000.0,
        maint_margin_ratio=0.005,
        cum=0.0,
        bracket_source="test",
        synced_at_ms=0,
    )


def _bar(
    decision_bar_ms: int,
    close: float,
    *,
    mark_close: float | None = None,
    quote_volume: float = 10_000_000.0,
) -> BarMarketState:
    mc = close if mark_close is None else mark_close
    return BarMarketState(
        decision_bar_ms=decision_bar_ms,
        open_time_ms=decision_bar_ms - HOUR_MS,
        close=close,
        high=close * 1.01,
        low=close * 0.99,
        quote_volume=quote_volume,
        mark_close=mc,
        mark_high=mc * 1.01,
        mark_low=mc * 0.99,
    )


def test_dry_run_broker_exact_accounting_parity_with_backtest_broker() -> None:
    symbols = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")
    specs = {
        "AUSDT": _spec("AUSDT", funding_interval_hours=8),
        "BUSDT": _spec("BUSDT", funding_interval_hours=8),
        "CUSDT": _spec("CUSDT", funding_interval_hours=4),
        "DUSDT": _spec("DUSDT", funding_interval_hours=1),
    }
    brackets = {s: (_bracket(s),) for s in symbols}
    cost_model = CostModelConfig(taker_fee_rate=0.0005, base_slippage_bps=1.5)

    portfolio_cfg = FactorPortfolioConfig(
        name="parity_portfolio",
        factors=(
            FactorWeight(
                factor=FactorSpec(
                    name="sig",
                    category="trend_momentum",
                    expr=parse_factor("close"),
                    description="Synthetic signal for Broker parity",
                ),
                weight=1.0,
            ),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.6,
            max_gross_leverage=2.0,
            max_single_exposure=0.40,
            max_net_exposure=0.05,
            no_trade_band=0.05,
            target_annual_volatility=None,
            drawdown_half_threshold=0.15,
            drawdown_kill_threshold=0.25,
            score_normalization="none",
            score_clip=None,
        ),
    )

    bt_broker = BacktestBroker(
        specs=specs,
        brackets=brackets,
        config=BacktestBrokerConfig(initial_equity=10_000.0, cost_model=cost_model),
    )
    dr_broker = DryRunBroker(
        specs=specs,
        brackets=brackets,
        config=DryRunBrokerConfig(initial_equity=10_000.0, cost_model=cost_model),
    )
    assert isinstance(dr_broker, Broker)

    bt_engine = FactorPortfolioEngine(portfolio_cfg)
    dr_engine = FactorPortfolioEngine(portfolio_cfg)
    mask = {s: True for s in symbols}

    # Multi-bar sequence: open -> No-Trade Band suppress -> funding + reversal -> drawdown brake
    bar_sequence: list[
        tuple[int, dict[str, BarMarketState], list[FundingSettlementInput], dict[str, float]]
    ] = [
        (
            1 * HOUR_MS,
            {
                s: _bar(1 * HOUR_MS, px)
                for s, px in zip(symbols, (100.0, 50.0, 20.0, 10.0), strict=True)
            },
            [],
            {"AUSDT": 1.0, "BUSDT": 1.0, "CUSDT": -1.0, "DUSDT": -1.0},
        ),
        (
            2 * HOUR_MS,
            {
                s: _bar(2 * HOUR_MS, px)
                for s, px in zip(symbols, (101.0, 49.5, 20.2, 9.9), strict=True)
            },
            [
                FundingSettlementInput(
                    funding_time_ms=2 * HOUR_MS,
                    symbol="DUSDT",
                    funding_rate=0.0003,
                    funding_interval_hours=1,
                    mark_price=9.9,
                )
            ],
            {"AUSDT": 1.01, "BUSDT": 0.99, "CUSDT": -1.01, "DUSDT": -0.99},
        ),
        (
            4 * HOUR_MS,
            {
                s: _bar(4 * HOUR_MS, px)
                for s, px in zip(symbols, (104.0, 52.0, 19.0, 9.5), strict=True)
            },
            [
                FundingSettlementInput(
                    funding_time_ms=4 * HOUR_MS,
                    symbol="CUSDT",
                    funding_rate=-0.0004,
                    funding_interval_hours=4,
                    mark_price=19.0,
                ),
                FundingSettlementInput(
                    funding_time_ms=4 * HOUR_MS,
                    symbol="DUSDT",
                    funding_rate=0.0002,
                    funding_interval_hours=1,
                    mark_price=9.5,
                ),
            ],
            # Signal flip triggers bilateral reversal legs on all 4 contracts
            {"AUSDT": -1.0, "BUSDT": -1.0, "CUSDT": 1.0, "DUSDT": 1.0},
        ),
        (
            8 * HOUR_MS,
            {
                s: _bar(8 * HOUR_MS, px)
                for s, px in zip(symbols, (118.0, 58.0, 16.5, 8.2), strict=True)
            },
            [
                FundingSettlementInput(
                    funding_time_ms=8 * HOUR_MS,
                    symbol="AUSDT",
                    funding_rate=0.0005,
                    funding_interval_hours=8,
                    mark_price=118.0,
                ),
                FundingSettlementInput(
                    funding_time_ms=8 * HOUR_MS,
                    symbol="BUSDT",
                    funding_rate=0.0002,
                    funding_interval_hours=8,
                    mark_price=58.0,
                ),
            ],
            {"AUSDT": -1.0, "BUSDT": -1.0, "CUSDT": 1.0, "DUSDT": 1.0},
        ),
    ]

    for bar_ms, states, settlements, sig_values in bar_sequence:
        bt_broker.advance_bar(bar_ms, states)
        dr_broker.advance_bar(bar_ms, states)

        bt_fund = bt_broker.settle_funding(bar_ms, settlements)
        dr_fund = dr_broker.settle_funding(bar_ms, settlements)
        assert dr_fund == bt_fund

        bt_snap_pre = bt_broker.get_account_snapshot()
        dr_snap_pre = dr_broker.get_account_snapshot()
        assert dr_snap_pre == bt_snap_pre

        bt_pos = bt_broker.get_positions()
        dr_pos = dr_broker.get_positions()
        bt_exp = {
            s: (bt_pos[s].notional / bt_snap_pre.equity if s in bt_pos else 0.0) for s in symbols
        }
        dr_exp = {
            s: (dr_pos[s].notional / dr_snap_pre.equity if s in dr_pos else 0.0) for s in symbols
        }

        bt_dec = bt_engine.decide_bar(
            decision_bar_ms=bar_ms,
            symbols=symbols,
            universe_mask=mask,
            factor_values={"sig": sig_values},
            current_exposures=bt_exp,
            drawdown=bt_snap_pre.drawdown,
        )
        dr_dec = dr_engine.decide_bar(
            decision_bar_ms=bar_ms,
            symbols=symbols,
            universe_mask=mask,
            factor_values={"sig": sig_values},
            current_exposures=dr_exp,
            drawdown=dr_snap_pre.drawdown,
        )
        assert dict(dr_dec.target_exposures) == dict(bt_dec.target_exposures)

        bt_res = bt_broker.execute_target_exposures(
            bar_ms,
            bt_dec.target_exposures,
            force_flatten_symbols=bt_dec.force_flattened_symbols,
            reason="kill_switch" if bt_dec.kill_switch_triggered else "rebalance",
        )
        dr_res = dr_broker.execute_target_exposures(
            bar_ms,
            dr_dec.target_exposures,
            force_flatten_symbols=dr_dec.force_flattened_symbols,
            reason="kill_switch" if dr_dec.kill_switch_triggered else "rebalance",
        )
        assert dr_res.fills == bt_res.fills
        assert dr_res.account_after == bt_res.account_after

    assert dr_broker.fills == bt_broker.fills
    assert dr_broker.funding_events == bt_broker.funding_events
    assert dr_broker.get_positions() == bt_broker.get_positions()
    assert dr_broker.get_account_snapshot() == bt_broker.get_account_snapshot()
    assert dr_broker.reconcile().in_sync is True
    assert bt_broker.reconcile().in_sync is True


def test_dry_run_broker_executes_buys_at_live_ask_and_sells_at_live_bid() -> None:
    specs = {"BTCUSDT": _spec("BTCUSDT"), "ETHUSDT": _spec("ETHUSDT")}
    zero_cost = CostModelConfig(
        taker_fee_rate=0.0,
        base_slippage_bps=0.0,
        volatility_slippage_coeff=0.0,
        liquidity_slippage_coeff=0.0,
        fallback_slippage_bps=0.0,
        cost_multiplier=0.0,
    )
    broker = DryRunBroker(
        specs=specs,
        config=DryRunBrokerConfig(initial_equity=10_000.0, cost_model=zero_cost),
    )
    broker.advance_bar(
        HOUR_MS,
        {"BTCUSDT": _bar(HOUR_MS, 100.0), "ETHUSDT": _bar(HOUR_MS, 50.0)},
        book_tickers={
            "BTCUSDT": BookTickerEvent(
                symbol="BTCUSDT",
                bid_price=99.5,
                ask_price=100.5,
                event_time_ms=HOUR_MS,
            ),
            "ETHUSDT": BookTickerEvent(
                symbol="ETHUSDT",
                bid_price=49.6,
                ask_price=50.4,
                event_time_ms=HOUR_MS,
            ),
        },
    )

    res = broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 0.5, "ETHUSDT": -0.5})
    fills_by_sym = {f.symbol: f for f in res.fills}
    assert fills_by_sym["BTCUSDT"].side == "BUY"
    assert fills_by_sym["BTCUSDT"].execution_price == pytest.approx(100.5, abs=1e-12)
    assert fills_by_sym["BTCUSDT"].slippage_cost == pytest.approx(
        fills_by_sym["BTCUSDT"].quantity * 0.5, abs=1e-12
    )

    assert fills_by_sym["ETHUSDT"].side == "SELL"
    assert fills_by_sym["ETHUSDT"].execution_price == pytest.approx(49.6, abs=1e-12)
    assert fills_by_sym["ETHUSDT"].slippage_cost == pytest.approx(
        fills_by_sym["ETHUSDT"].quantity * 0.4, abs=1e-12
    )
    assert broker.reconcile().in_sync is True


def test_sqlite_audit_ledger_wal_persistence_dedup_hooks_and_status_snapshot(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state" / "dry_run.sqlite"
    portfolio_cfg = FactorPortfolioConfig(
        name="ledger_test_portfolio",
        factors=(
            FactorWeight(
                factor=FactorSpec(
                    name="sig_a",
                    category="trend_momentum",
                    expr=parse_factor("close"),
                    description="Test factor A",
                ),
                weight=0.6,
            ),
            FactorWeight(
                factor=FactorSpec(
                    name="sig_b",
                    category="carry_funding",
                    expr=parse_factor("funding_rate"),
                    description="Test factor B",
                ),
                weight=0.4,
            ),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.50,
            no_trade_band=0.02,
            target_annual_volatility=None,
            score_normalization="none",
            score_clip=None,
        ),
    )
    symbols = ("BTCUSDT", "ETHUSDT")
    specs = {s: _spec(s) for s in symbols}
    broker = DryRunBroker(
        specs=specs,
        config=DryRunBrokerConfig(initial_equity=10_000.0, cost_model=CostModelConfig()),
    )
    engine = FactorPortfolioEngine(portfolio_cfg)

    broker.advance_bar(HOUR_MS, {"BTCUSDT": _bar(HOUR_MS, 100.0), "ETHUSDT": _bar(HOUR_MS, 50.0)})
    dec1 = engine.decide_bar(
        decision_bar_ms=HOUR_MS,
        symbols=symbols,
        universe_mask={"BTCUSDT": True, "ETHUSDT": True},
        factor_values={
            "sig_a": {"BTCUSDT": 1.0, "ETHUSDT": -1.0},
            "sig_b": {"BTCUSDT": 0.5, "ETHUSDT": -0.5},
        },
        current_exposures={"BTCUSDT": 0.0, "ETHUSDT": 0.0},
        drawdown=0.0,
    )
    rebal1 = broker.execute_target_exposures(HOUR_MS, dec1.target_exposures)
    funding1 = broker.settle_funding(
        HOUR_MS,
        [
            FundingSettlementInput(
                funding_time_ms=HOUR_MS,
                symbol="BTCUSDT",
                funding_rate=0.0001,
                funding_interval_hours=8,
                mark_price=100.0,
            )
        ],
    )
    snap1 = broker.get_account_snapshot()

    with SQLiteAuditLedger(db_path) as ledger:
        state = ledger.initialize_or_load(
            mode="dry-run",
            portfolio_config=portfolio_cfg,
            initial_equity=10_000.0,
            now_ms=HOUR_MS,
        )
        assert state.last_decision_bar_ms == 0
        assert state.peak_equity == 10_000.0

        # #11 headroom hook: in_progress_decision_bar_ms
        ledger.begin_rebalance(
            decision_bar_ms=HOUR_MS,
            target_exposures=dec1.target_exposures,
            now_ms=HOUR_MS,
        )
        mid_state = ledger.load_state()
        assert mid_state is not None
        assert mid_state.in_progress_decision_bar_ms == HOUR_MS

        ledger.commit_decision_bar(
            DecisionBarCommit(
                decision_bar_ms=HOUR_MS,
                account=snap1,
                positions=broker.get_positions(),
                fills=rebal1.fills,
                funding_events=funding1,
                attribution=dec1.attribution,
                rebalanced=True,
                bar_fees=sum(f.fee for f in rebal1.fills),
                bar_slippage_cost=sum(f.slippage_cost for f in rebal1.fills),
                bar_funding_pnl=sum(ev.cash_flow for ev in funding1),
                bar_turnover=sum(f.notional for f in rebal1.fills) / 10_000.0,
                vol_scale=dec1.vol_scale,
                drawdown_scale=dec1.drawdown_scale,
                liquidation_clearance=broker.liquidation_clearance,
                prev_equity=snap1.equity,
                lagged_returns=[0.001, -0.002],
                engine_state=engine.export_state(),
                now_ms=HOUR_MS + 50,
            )
        )

        # Duplicate funding insert must be deduplicated cleanly
        ledger.record_funding_events(funding1, now_ms=HOUR_MS + 60)
        assert len(ledger.load_funding_events()) == 1

        # #10 headroom hook: Kill-Switch latch persistence
        ledger.set_kill_switch(
            active=True,
            reason="hard_drawdown",
            triggered_at_ms=HOUR_MS + 100,
            details={"drawdown": 0.26},
            now_ms=HOUR_MS + 100,
        )
        ledger.checkpoint()

    # Verify WAL journal mode directly on the persisted file
    with sqlite3.connect(db_path) as raw_conn:
        mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

    # Reopen ledger and verify full state & status snapshot round-trip
    with SQLiteAuditLedger(db_path) as reopened:
        loaded = reopened.load_state()
        assert loaded is not None
        assert loaded.last_decision_bar_ms == HOUR_MS
        assert loaded.in_progress_decision_bar_ms is None
        assert loaded.peak_equity == pytest.approx(snap1.peak_equity, abs=1e-12)
        assert loaded.kill_switch_active is True
        assert loaded.kill_switch_reason == "hard_drawdown"
        assert loaded.lagged_returns == (0.001, -0.002)

        restored_engine = FactorPortfolioEngine(portfolio_cfg)
        restored_engine.restore_state(loaded.engine_state)
        assert restored_engine.export_state() == engine.export_state()

        status = reopened.build_status_snapshot(recent_fills_limit=5)
        assert status.mode == "dry-run"
        assert status.portfolio_name == "ledger_test_portfolio"
        assert status.last_decision_bar_ms == HOUR_MS
        assert status.equity == pytest.approx(snap1.equity, abs=1e-12)
        assert status.cumulative_funding_pnl == pytest.approx(
            snap1.cumulative_funding_pnl, abs=1e-12
        )
        assert status.kill_switch_active is True
        assert len(status.positions) == 2
        assert len(status.recent_fills) == 2
        assert set(status.factor_attribution.keys()) == {"sig_a", "sig_b"}


class _FakeMainnetPublicExchange:
    """In-memory Binance USD-M public REST + stream fixture (strictly zero private endpoints)."""

    def __init__(
        self,
        *,
        start_ms: int,
        hours: int,
        spread_frac: float = 0.0,
        price_override: dict[tuple[str, int], float] | None = None,
    ) -> None:
        self.start_ms = start_ms
        self.hours = hours
        self.spread_frac = spread_frac
        self.symbol_params = [
            ("BTCUSDT", 100.0, 0.0012, 8, 0.0001, 20_000_000.0),
            ("ETHUSDT", 50.0, 0.0006, 8, 0.00005, 15_000_000.0),
            ("SOLUSDT", 20.0, -0.0004, 4, -0.0001, 10_000_000.0),
            ("XRPUSDT", 10.0, -0.0010, 1, -0.00005, 8_000_000.0),
        ]
        self.symbols = tuple(item[0] for item in self.symbol_params)
        self.klines: dict[str, list[dict[str, Any]]] = {}
        self.funding: dict[str, list[dict[str, Any]]] = {}
        overrides = price_override or {}

        for idx, (sym, base_px, drift, fund_interval, fund_rate, qvol) in enumerate(
            self.symbol_params
        ):
            krows: list[dict[str, Any]] = []
            frows: list[dict[str, Any]] = []
            for h in range(hours):
                open_ms = start_ms + h * HOUR_MS
                close_ms = open_ms + HOUR_MS - 1
                dec_ms = open_ms + HOUR_MS
                px = overrides.get(
                    (sym, h),
                    float(base_px * math.exp(drift * h + 0.003 * math.sin(h * 0.4 + idx))),
                )
                mark_px = px * (1.0 + 0.0001 * math.cos(h * 0.2))
                vol = qvol / px
                krows.append(
                    {
                        "open_time_ms": open_ms,
                        "close_time_ms": close_ms,
                        "decision_bar_ms": dec_ms,
                        "open": px,
                        "high": px * 1.005,
                        "low": px * 0.995,
                        "close": px,
                        "mark_open": mark_px,
                        "mark_high": mark_px * 1.005,
                        "mark_low": mark_px * 0.995,
                        "mark_close": mark_px,
                        "volume": vol,
                        "quote_volume": qvol,
                        "trade_count": 250,
                        "taker_buy_volume": vol * 0.52,
                        "taker_buy_quote_volume": qvol * 0.52,
                    }
                )
                if (dec_ms // HOUR_MS) % fund_interval == 0:
                    frows.append(
                        {
                            "symbol": sym,
                            "fundingTime": dec_ms,
                            "fundingRate": f"{fund_rate:.8f}",
                            "markPrice": f"{mark_px:.8f}",
                            "fundingIntervalHours": fund_interval,
                        }
                    )
            self.klines[sym] = krows
            self.funding[sym] = frows

        self.current_bar_idx: int = hours - 1

    def write_parquet_store(self, root: Path) -> ParquetMarketStore:
        store = ParquetMarketStore(root)
        specs: list[ContractSpec] = []
        brackets: list[MarginBracket] = []
        with store.transaction() as tx:
            for sym, _base, _drift, fund_interval, _rate, _qvol in self.symbol_params:
                rows = self.klines[sym]
                n = len(rows)
                nan_col = np.full(n, math.nan, dtype=np.float64)
                bars_df = pd.DataFrame(
                    {
                        "symbol": [sym] * n,
                        "open_time_ms": np.array([r["open_time_ms"] for r in rows], dtype=np.int64),
                        "close_time_ms": np.array(
                            [r["close_time_ms"] for r in rows], dtype=np.int64
                        ),
                        "decision_bar_ms": np.array(
                            [r["decision_bar_ms"] for r in rows], dtype=np.int64
                        ),
                        "open": np.array([r["open"] for r in rows], dtype=np.float64),
                        "high": np.array([r["high"] for r in rows], dtype=np.float64),
                        "low": np.array([r["low"] for r in rows], dtype=np.float64),
                        "close": np.array([r["close"] for r in rows], dtype=np.float64),
                        "volume": np.array([r["volume"] for r in rows], dtype=np.float64),
                        "quote_volume": np.array(
                            [r["quote_volume"] for r in rows], dtype=np.float64
                        ),
                        "trade_count": np.array([r["trade_count"] for r in rows], dtype=np.int64),
                        "taker_buy_volume": np.array(
                            [r["taker_buy_volume"] for r in rows], dtype=np.float64
                        ),
                        "taker_buy_quote_volume": np.array(
                            [r["taker_buy_quote_volume"] for r in rows], dtype=np.float64
                        ),
                        "mark_open": np.array([r["mark_open"] for r in rows], dtype=np.float64),
                        "mark_high": np.array([r["mark_high"] for r in rows], dtype=np.float64),
                        "mark_low": np.array([r["mark_low"] for r in rows], dtype=np.float64),
                        "mark_close": np.array([r["mark_close"] for r in rows], dtype=np.float64),
                        "index_open": np.array([r["open"] for r in rows], dtype=np.float64),
                        "index_high": np.array([r["high"] for r in rows], dtype=np.float64),
                        "index_low": np.array([r["low"] for r in rows], dtype=np.float64),
                        "index_close": np.array([r["close"] for r in rows], dtype=np.float64),
                        "premium_open": np.zeros(n, dtype=np.float64),
                        "premium_high": np.zeros(n, dtype=np.float64),
                        "premium_low": np.zeros(n, dtype=np.float64),
                        "premium_close": np.zeros(n, dtype=np.float64),
                        "open_interest": nan_col,
                        "open_interest_value": nan_col,
                        "top_trader_account_ls_ratio": nan_col,
                        "top_trader_position_ls_ratio": nan_col,
                        "global_account_ls_ratio": nan_col,
                        "taker_buy_sell_vol_ratio": nan_col,
                        "metrics_sample_count": np.zeros(n, dtype=np.int32),
                    }
                )
                frows = self.funding[sym]
                funding_df = pd.DataFrame(
                    {
                        "symbol": [sym] * len(frows),
                        "funding_time_ms": np.array(
                            [int(f["fundingTime"]) for f in frows], dtype=np.int64
                        ),
                        "funding_rate": np.array(
                            [float(f["fundingRate"]) for f in frows], dtype=np.float64
                        ),
                        "funding_interval_hours": np.array(
                            [int(f["fundingIntervalHours"]) for f in frows], dtype=np.int32
                        ),
                    }
                )
                tx.prepare_symbol_partitions(
                    symbol=sym, bars_frame=bars_df, funding_frame=funding_df
                )
                specs.append(_spec(sym, funding_interval_hours=fund_interval))
                brackets.append(_bracket(sym))
            tx.prepare_metadata(contracts=specs, brackets=brackets, manifest={"schema_version": 1})
            tx.commit()
        return store

    def make_stream_events(self, bar_indices: list[int]) -> list[Any]:
        events: list[Any] = []
        for h in bar_indices:
            for sym in self.symbols:
                row = self.klines[sym][h]
                close = row["close"]
                half = close * self.spread_frac
                events.append(
                    BookTickerEvent(
                        symbol=sym,
                        bid_price=close - half,
                        ask_price=close + half,
                        event_time_ms=row["decision_bar_ms"],
                    )
                )
                events.append(
                    MarkPriceEvent(
                        symbol=sym,
                        mark_price=row["mark_close"],
                        index_price=close,
                        funding_rate=0.0,
                        next_funding_time_ms=row["decision_bar_ms"] + HOUR_MS,
                        event_time_ms=row["decision_bar_ms"],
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
                        event_time_ms=row["decision_bar_ms"],
                    )
                )
        return events

    def handle_http(self, req: HttpRequest) -> HttpResponse:
        # Strict guarantee: Dry-Run Mode must never invoke authenticated or private APIs.
        assert "X-MBX-APIKEY" not in req.headers
        assert "signature" not in req.params
        assert "/fapi/v2/" not in req.url
        assert "/fapi/v1/order" not in req.url
        assert "/fapi/v1/income" not in req.url

        if req.url.endswith("/fapi/v1/fundingInfo"):
            return _json_response(
                [
                    {"symbol": sym, "fundingIntervalHours": fi}
                    for sym, _b, _d, fi, _r, _q in self.symbol_params
                ],
                url=req.url,
            )
        if req.url.endswith("/fapi/v1/exchangeInfo"):
            return _json_response(
                {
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
                                {
                                    "filterType": "LOT_SIZE",
                                    "stepSize": "0.001",
                                    "minQty": "0.001",
                                },
                                {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                            ],
                        }
                        for sym in self.symbols
                    ]
                },
                url=req.url,
            )
        if req.url.endswith("/fapi/v1/leverageBracket"):
            return _json_response(
                [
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
                ],
                url=req.url,
            )
        if (
            req.url.endswith("/fapi/v1/klines")
            or req.url.endswith("/fapi/v1/markPriceKlines")
            or req.url.endswith("/fapi/v1/indexPriceKlines")
            or req.url.endswith("/fapi/v1/premiumIndexKlines")
        ):
            sym = req.params.get("symbol") or req.params.get("pair") or ""
            start_t = int(req.params.get("startTime", "0"))
            end_t = int(req.params.get("endTime", str(10**18)))
            is_mark = req.url.endswith("/fapi/v1/markPriceKlines")
            is_prem = req.url.endswith("/fapi/v1/premiumIndexKlines")
            out: list[list[Any]] = []
            for r in self.klines.get(sym, []):
                if start_t <= r["open_time_ms"] <= end_t:
                    if is_prem:
                        o, h, lo, c = 0.0, 0.0, 0.0, 0.0
                    elif is_mark:
                        o, h, lo, c = r["mark_open"], r["mark_high"], r["mark_low"], r["mark_close"]
                    else:
                        o, h, lo, c = r["open"], r["high"], r["low"], r["close"]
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
            return _json_response(out, url=req.url)
        if req.url.endswith("/fapi/v1/fundingRate"):
            sym = req.params.get("symbol", "")
            start_t = int(req.params.get("startTime", "0"))
            end_t = int(req.params.get("endTime", str(10**18)))
            matched = [
                f for f in self.funding.get(sym, []) if start_t <= int(f["fundingTime"]) <= end_t
            ]
            return _json_response(matched, url=req.url)
        if req.url.endswith("/fapi/v1/ticker/bookTicker"):
            idx = self.current_bar_idx
            rows = []
            for sym in self.symbols:
                r = self.klines[sym][idx]
                close = r["close"]
                half = close * self.spread_frac
                rows.append(
                    {
                        "symbol": sym,
                        "bidPrice": f"{close - half:.10f}",
                        "bidQty": "10.0",
                        "askPrice": f"{close + half:.10f}",
                        "askQty": "10.0",
                        "time": r["decision_bar_ms"],
                    }
                )
            return _json_response(rows, url=req.url)
        if req.url.endswith("/fapi/v1/premiumIndex"):
            idx = self.current_bar_idx
            rows = []
            for sym in self.symbols:
                r = self.klines[sym][idx]
                rows.append(
                    {
                        "symbol": sym,
                        "markPrice": f"{r['mark_close']:.10f}",
                        "indexPrice": f"{r['close']:.10f}",
                        "lastFundingRate": "0.0001",
                        "nextFundingTime": r["decision_bar_ms"] + HOUR_MS,
                        "time": r["decision_bar_ms"],
                    }
                )
            return _json_response(rows, url=req.url)
        raise AssertionError(f"Unexpected public REST request: {req.method} {req.url}")


def test_dry_run_runner_end_to_end_matches_run_backtest_with_exact_parity(tmp_path: Path) -> None:
    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _FakeMainnetPublicExchange(start_ms=start_ms, hours=48, spread_frac=0.0)
    store = exchange.write_parquet_store(tmp_path / "store")

    portfolio_cfg = FactorPortfolioConfig(
        name="momentum_and_funding_dry_parity",
        factors=(
            FactorWeight(factor=get_seed_factor("momentum_24h"), weight=0.6),
            FactorWeight(factor=get_seed_factor("funding_carry_24h"), weight=0.4),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.2,
            max_gross_leverage=2.0,
            max_single_exposure=0.35,
            max_net_exposure=0.05,
            no_trade_band=0.02,
            target_annual_volatility=0.30,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )
    cost_model = CostModelConfig(taker_fee_rate=0.0005, base_slippage_bps=1.0)

    bt_result = run_backtest(
        store,
        portfolio_cfg,
        BacktestConfig(
            initial_equity=10_000.0,
            cost_model=cost_model,
            use_dynamic_universe=False,
        ),
    )

    # Stream all 48 bars through DryRunRunner via outer MarketStream + HttpTransport + Clock
    stream = InMemoryMarketStream(exchange.make_stream_events(list(range(48))))
    http = InMemoryHttpTransport(exchange.handle_http)
    clock = ManualClock(datetime(2025, 1, 1, 0, 0, tzinfo=UTC))
    ledger_path = tmp_path / "runtime" / "parity.sqlite"

    dry_result = run_dry_run(
        portfolio_cfg,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            cost_model=cost_model,
            symbols=exchange.symbols,
            warmup_bars=0,
        ),
        http=http,
        clock=clock,
        market_stream=stream,
    )

    assert dry_result.processed_bars == 48
    assert dry_result.reconciliation.in_sync is True
    assert dry_result.status.equity == pytest.approx(bt_result.metrics.final_equity, abs=1e-9)
    assert dry_result.status.cumulative_funding_pnl == pytest.approx(
        bt_result.metrics.total_funding_pnl, abs=1e-9
    )
    assert dry_result.status.cumulative_fees == pytest.approx(
        bt_result.metrics.total_fees, abs=1e-9
    )
    assert dry_result.status.total_fill_count == len(bt_result.fills)
    with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
        assert ledger.load_fills() == bt_result.fills
        assert ledger.load_funding_events() == bt_result.funding_events


def test_dry_run_runner_idempotent_restart_recovery_preserves_peak_equity_and_bbo_fills(
    tmp_path: Path,
) -> None:
    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    # Create a 36-hour series where bars 30..35 drop sharply after peaking so peak_equity > equity
    overrides: dict[tuple[str, int], float] = {}
    for h in range(32, 36):
        overrides[("BTCUSDT", h)] = 85.0
        overrides[("ETHUSDT", h)] = 43.0
        overrides[("SOLUSDT", h)] = 23.0
        overrides[("XRPUSDT", h)] = 11.5
    exchange = _FakeMainnetPublicExchange(
        start_ms=start_ms,
        hours=36,
        spread_frac=0.002,
        price_override=overrides,
    )
    portfolio_cfg = FactorPortfolioConfig(
        name="restart_recovery_portfolio",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.2,
            max_gross_leverage=2.0,
            max_single_exposure=0.35,
            no_trade_band=0.02,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )
    ledger_path = tmp_path / "runtime" / "restart.sqlite"
    http = InMemoryHttpTransport(exchange.handle_http)
    clock = ManualClock(datetime(2025, 1, 2, 8, 0, tzinfo=UTC))

    # Session 1: process bars 0..31 (32 bars)
    stream_1 = InMemoryMarketStream(exchange.make_stream_events(list(range(32))))
    res_1 = run_dry_run(
        portfolio_cfg,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=0,
        ),
        http=http,
        clock=clock,
        market_stream=stream_1,
    )
    assert res_1.processed_bars == 32
    assert res_1.status.total_fill_count > 0
    peak_after_session_1 = res_1.status.peak_equity
    fills_after_session_1 = res_1.status.total_fill_count

    # Verify live BBO fills crossed the ask/bid spread
    with SQLiteAuditLedger(ledger_path, read_only=True) as ledger:
        first_fill = ledger.load_fills()[0]
        if first_fill.side == "BUY":
            assert first_fill.execution_price > first_fill.reference_price * 1.0019
        else:
            assert first_fill.execution_price < first_fill.reference_price * 0.9981

    # Session 2 (process restart): replay duplicate bars 30, 31 PLUS new bars 32..35
    clock.advance(4 * 3600)
    stream_2 = InMemoryMarketStream(exchange.make_stream_events([30, 31, 32, 33, 34, 35]))
    res_2 = run_dry_run(
        portfolio_cfg,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=exchange.symbols,
            warmup_bars=32,
        ),
        http=http,
        clock=clock,
        market_stream=stream_2,
    )

    assert res_2.skipped_duplicate_bars == 2
    assert res_2.processed_bars == 4
    assert res_2.status.total_decision_bars == 36
    assert res_2.status.peak_equity >= peak_after_session_1 - 1e-12
    assert res_2.status.drawdown > 0.0
    assert res_2.status.total_fill_count >= fills_after_session_1
    assert res_2.reconciliation.in_sync is True


def test_cli_trade_dry_run_and_status_end_to_end_without_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _FakeMainnetPublicExchange(start_ms=start_ms, hours=32, spread_frac=0.001)
    ledger_path = tmp_path / "runtime" / "cli_dry_run.sqlite"
    portfolio_path = tmp_path / "locked_portfolio.json"

    portfolio_cfg = FactorPortfolioConfig(
        name="cli_dry_run_portfolio",
        factors=(
            FactorWeight(factor=get_seed_factor("momentum_24h"), weight=0.6),
            FactorWeight(factor=get_seed_factor("funding_carry_24h"), weight=0.4),
        ),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.2,
            max_gross_leverage=2.0,
            max_single_exposure=0.35,
            no_trade_band=0.02,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )
    portfolio_path.write_text(portfolio_cfg.to_json(), encoding="utf-8")

    # 1. Run `trade --mode dry-run` over injected outer seam (Clock + HttpTransport + MarketStream)
    stream_1 = InMemoryMarketStream(exchange.make_stream_events(list(range(28))))
    http = InMemoryHttpTransport(exchange.handle_http)
    clock = ManualClock(datetime(2025, 1, 2, 4, 0, tzinfo=UTC))

    trade_out = io.StringIO()
    trade_err = io.StringIO()
    exit_code = run_cli(
        [
            "trade",
            "--mode",
            "dry-run",
            "--portfolio-config",
            str(portfolio_path),
            "--ledger",
            str(ledger_path),
            "--symbols",
            ",".join(exchange.symbols),
            "--warmup-bars",
            "0",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=http, market_stream=stream_1),
        stdout=trade_out,
        stderr=trade_err,
    )
    assert exit_code == 0, trade_err.getvalue()
    trade_payload = json.loads(trade_out.getvalue())
    assert trade_payload["mode"] == "dry-run"
    assert trade_payload["processed_bars"] == 28
    assert trade_payload["reconciliation"]["in_sync"] is True
    assert trade_payload["status"]["total_fill_count"] > 0

    # 2. Restart `trade --mode dry-run` WITHOUT passing --portfolio-config (resumes from SQLite)
    # Replay duplicate bar 27 + new bars 28..31
    stream_2 = InMemoryMarketStream(exchange.make_stream_events([27, 28, 29, 30, 31]))
    restart_out = io.StringIO()
    restart_err = io.StringIO()
    restart_code = run_cli(
        [
            "trade",
            "--mode",
            "dry-run",
            "--ledger",
            str(ledger_path),
            "--symbols",
            ",".join(exchange.symbols),
            "--warmup-bars",
            "28",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=http, market_stream=stream_2),
        stdout=restart_out,
        stderr=restart_err,
    )
    assert restart_code == 0, restart_err.getvalue()
    restart_payload = json.loads(restart_out.getvalue())
    assert restart_payload["skipped_duplicate_bars"] == 1
    assert restart_payload["processed_bars"] == 4
    assert restart_payload["status"]["total_decision_bars"] == 32

    # 3. Inspect `status --json` with a transport that forbids ANY network call
    def _forbid_http(req: HttpRequest) -> HttpResponse:
        raise AssertionError(f"status CLI must not make network calls: {req.url}")

    offline_ctx = RuntimeContext(clock=clock, http=InMemoryHttpTransport(_forbid_http))
    status_json_out = io.StringIO()
    status_json_err = io.StringIO()
    status_code = run_cli(
        ["status", "--ledger", str(ledger_path), "--json"],
        context=offline_ctx,
        stdout=status_json_out,
        stderr=status_json_err,
    )
    assert status_code == 0, status_json_err.getvalue()
    status_payload = json.loads(status_json_out.getvalue())
    assert status_payload["mode"] == "dry-run"
    assert status_payload["portfolio_name"] == "cli_dry_run_portfolio"
    assert status_payload["equity"] > 0.0
    assert status_payload["peak_equity"] >= status_payload["equity"]
    assert "cumulative_funding_pnl" in status_payload
    assert "drawdown" in status_payload
    assert len(status_payload["positions"]) > 0
    assert set(status_payload["factor_attribution"].keys()) == {
        "momentum_24h",
        "funding_carry_24h",
    }
    assert len(status_payload["recent_fills"]) > 0

    # 4. Inspect human-readable `status` text output
    status_txt_out = io.StringIO()
    status_txt_err = io.StringIO()
    txt_code = run_cli(
        ["status", "--ledger", str(ledger_path)],
        context=offline_ctx,
        stdout=status_txt_out,
        stderr=status_txt_err,
    )
    assert txt_code == 0, status_txt_err.getvalue()
    text = status_txt_out.getvalue()
    assert "cli_dry_run_portfolio" in text
    assert "Funding Settlement" in text
    assert "Gross Leverage" in text
    assert "momentum_24h" in text
    assert "funding_carry_24h" in text

    # 5. Missing ledger returns clean error
    missing_out = io.StringIO()
    missing_err = io.StringIO()
    missing_code = run_cli(
        ["status", "--ledger", str(tmp_path / "missing.sqlite")],
        context=offline_ctx,
        stdout=missing_out,
        stderr=missing_err,
    )
    assert missing_code == 1
    assert "does not exist" in missing_err.getvalue().lower()
    assert sys.modules.get("torch") is None


def test_cli_trade_dry_run_rest_poll_once_mode_without_market_stream(tmp_path: Path) -> None:
    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    exchange = _FakeMainnetPublicExchange(start_ms=start_ms, hours=32, spread_frac=0.001)
    exchange.current_bar_idx = 31
    ledger_path = tmp_path / "runtime" / "rest_once.sqlite"
    http = InMemoryHttpTransport(exchange.handle_http)
    # Clock sits 5 seconds after bar 32 closed (start_ms + 32h)
    clock = ManualClock(datetime(2025, 1, 2, 8, 0, 5, tzinfo=UTC))

    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(
        [
            "trade",
            "--mode",
            "dry-run",
            "--seed-factors",
            "momentum_24h",
            "--ledger",
            str(ledger_path),
            "--symbols",
            ",".join(exchange.symbols),
            "--warmup-bars",
            "28",
            "--once",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=http),
        stdout=out,
        stderr=err,
    )
    assert code == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["processed_bars"] == 1
    assert payload["reconciliation"]["in_sync"] is True
    assert payload["status"]["total_fill_count"] > 0


def test_online_dynamic_universe_exit_and_impending_delisting_auto_flatten_held_contracts(
    tmp_path: Path,
) -> None:
    """Held contracts exiting the dynamic Universe or facing delisting must auto-flatten."""
    # Start on Sunday 2025-01-05 00:00 UTC so Monday 2025-01-06 00:00 UTC (h=24) is a weekly
    # Universe rebalance boundary, and Monday 2025-01-13 00:00 UTC (h=192) is the second boundary.
    start_ms = int(datetime(2025, 1, 5, 0, 0, tzinfo=UTC).timestamp() * 1000)
    hours = 200  # covers two weekly Monday 00:00 UTC boundaries (bar 24 and bar 192)
    symbols = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT")
    base_px = {
        "BTCUSDT": 100.0,
        "ETHUSDT": 50.0,
        "SOLUSDT": 20.0,
        "XRPUSDT": 10.0,
        "DOGEUSDT": 5.0,
        "AVAXUSDT": 30.0,
    }
    drifts = {
        "BTCUSDT": 0.002,
        "ETHUSDT": 0.001,
        "SOLUSDT": -0.001,
        "XRPUSDT": -0.002,
        "DOGEUSDT": 0.0015,
        "AVAXUSDT": -0.0015,
    }

    # Build 1h klines:
    # - Week 1 (hours 0..99): BTC, ETH, SOL, XRP are top quote_volume (rank 1..4); DOGE/AVAX 5..6.
    # - Week 2 (hours 100..199): DOGE & AVAX surge above XRP (XRP drops to rank 5 > exit_rank=4
    #   even after SOL delists!), so at bar 192 (Monday 00:00Z), XRP exits the Universe!
    # - Additionally, SOL has delivery_date_ms = start_ms + 210h, so at bar 186 (24h lead)
    #   SOL enters impending_delisting and must auto-flatten mid-period!
    sol_delivery_ms = start_ms + 210 * HOUR_MS
    klines: dict[str, list[dict[str, Any]]] = {}
    for sym in symbols:
        rows: list[dict[str, Any]] = []
        for h in range(hours):
            open_ms = start_ms + h * HOUR_MS
            dec_ms = open_ms + HOUR_MS
            px = base_px[sym] * math.exp(drifts[sym] * (h % 48))
            if h < 100:
                qvol_map = {
                    "BTCUSDT": 50e6,
                    "ETHUSDT": 40e6,
                    "SOLUSDT": 30e6,
                    "XRPUSDT": 20e6,
                    "DOGEUSDT": 1e6,
                    "AVAXUSDT": 0.8e6,
                }
            else:
                qvol_map = {
                    "BTCUSDT": 50e6,
                    "ETHUSDT": 40e6,
                    "SOLUSDT": 30e6,
                    "DOGEUSDT": 25e6,
                    "AVAXUSDT": 22e6,
                    "XRPUSDT": 0.5e6,
                }
            qvol = qvol_map[sym]
            vol = qvol / px
            rows.append(
                {
                    "open_time_ms": open_ms,
                    "close_time_ms": dec_ms - 1,
                    "decision_bar_ms": dec_ms,
                    "open": px,
                    "high": px * 1.002,
                    "low": px * 0.998,
                    "close": px,
                    "volume": vol,
                    "quote_volume": qvol,
                    "trade_count": 100,
                    "taker_buy_volume": vol * 0.5,
                    "taker_buy_quote_volume": qvol * 0.5,
                }
            )
        klines[sym] = rows

    def _handler(req: HttpRequest) -> HttpResponse:
        if req.url.endswith("/fapi/v1/fundingInfo"):
            return _json_response(
                [{"symbol": s, "fundingIntervalHours": 8} for s in symbols], url=req.url
            )
        if req.url.endswith("/fapi/v1/exchangeInfo"):
            return _json_response(
                {
                    "symbols": [
                        {
                            "symbol": s,
                            "pair": s,
                            "contractType": "PERPETUAL",
                            "status": "TRADING",
                            "baseAsset": s.removesuffix("USDT"),
                            "quoteAsset": "USDT",
                            "marginAsset": "USDT",
                            "onboardDate": start_ms - 60 * 24 * HOUR_MS,
                            "deliveryDate": (
                                sol_delivery_ms if s == "SOLUSDT" else 4_133_404_800_000
                            ),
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
                        for s in symbols
                    ]
                },
                url=req.url,
            )
        if req.url.endswith("/fapi/v1/leverageBracket"):
            return _json_response([], url=req.url, status_code=401)
        if (
            req.url.endswith("/fapi/v1/klines")
            or req.url.endswith("/fapi/v1/markPriceKlines")
            or req.url.endswith("/fapi/v1/indexPriceKlines")
            or req.url.endswith("/fapi/v1/premiumIndexKlines")
        ):
            sym = req.params.get("symbol") or req.params.get("pair") or ""
            start_t = int(req.params.get("startTime", "0"))
            end_t = int(req.params.get("endTime", str(10**18)))
            is_prem = req.url.endswith("/fapi/v1/premiumIndexKlines")
            out = []
            for r in klines.get(sym, []):
                if start_t <= r["open_time_ms"] <= end_t:
                    o, h_p, l_p, c = (
                        (0.0, 0.0, 0.0, 0.0)
                        if is_prem
                        else (r["open"], r["high"], r["low"], r["close"])
                    )
                    out.append(
                        [
                            r["open_time_ms"],
                            repr(o),
                            repr(h_p),
                            repr(l_p),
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
            return _json_response(out, url=req.url)
        if req.url.endswith("/fapi/v1/fundingRate"):
            return _json_response([], url=req.url)
        raise AssertionError(f"Unexpected URL: {req.url}")

    # Stream bars 180..194 (warmup loads bars 0..179):
    # - Bar 180: BTC, ETH, SOL, XRP are active in Universe -> positions opened in SOL & XRP.
    # - Bar 186 (24h before sol_delivery_ms=210h): SOL enters impending_delisting -> flattens.
    # - Bar 192 (Monday 00:00 UTC rebalance): XRP drops to rank 5 (> exit_rank=4) -> flattens.
    stream_events: list[MarketStreamEvent] = []
    for h in range(180, 194):
        for sym in symbols:
            r = klines[sym][h]
            stream_events.append(
                ClosedKlineEvent(
                    symbol=sym,
                    open_time_ms=r["open_time_ms"],
                    close_time_ms=r["close_time_ms"],
                    decision_bar_ms=r["decision_bar_ms"],
                    open=r["open"],
                    high=r["high"],
                    low=r["low"],
                    close=r["close"],
                    volume=r["volume"],
                    quote_volume=r["quote_volume"],
                    trade_count=r["trade_count"],
                    taker_buy_volume=r["taker_buy_volume"],
                    taker_buy_quote_volume=r["taker_buy_quote_volume"],
                    event_time_ms=r["decision_bar_ms"],
                )
            )

    portfolio = FactorPortfolioConfig(
        name="dynamic_universe_flatten_test",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=1.0,
            max_gross_leverage=2.0,
            max_single_exposure=0.40,
            no_trade_band=0.01,
            target_annual_volatility=None,
            macro_offset=MacroOffsetConfig(enabled=False),
        ),
        rebalance_cadence_hours=4,
    )
    universe_cfg = UniverseConfig(
        frequency="weekly",
        enter_rank=4,
        exit_rank=4,
        min_listing_days=1,
        volume_lookback_days=1,
        delisting_lead_hours=24,
    )
    # Clock sits at end of bar 180 for warmup bootstrap (fresh relative to stream events)
    bar180_ms = start_ms + 180 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp(bar180_ms / 1000.0, tz=UTC))
    ledger_path = tmp_path / "dynamic_universe.sqlite"

    held_sol_initially = False
    held_xrp_initially = False
    flattened_sol_at_delisting = False

    def _on_bar(rep: Any) -> None:
        nonlocal held_sol_initially, held_xrp_initially, flattened_sol_at_delisting
        with SQLiteAuditLedger(ledger_path, read_only=True) as ldg:
            pos_syms = set(ldg.load_positions().keys())
        if rep.decision_bar_ms == start_ms + 184 * HOUR_MS:
            held_sol_initially = "SOLUSDT" in pos_syms
            held_xrp_initially = "XRPUSDT" in pos_syms
        if rep.decision_bar_ms == start_ms + 186 * HOUR_MS:
            flattened_sol_at_delisting = "SOLUSDT" not in pos_syms

    res = run_dry_run(
        portfolio,
        DryRunConfig(
            ledger_path=ledger_path,
            initial_equity=10_000.0,
            symbols=symbols,
            warmup_bars=180,
            use_dynamic_universe=True,
            universe_config=universe_cfg,
        ),
        http=InMemoryHttpTransport(_handler),
        clock=clock,
        market_stream=InMemoryMarketStream(stream_events),
        on_bar=_on_bar,
    )

    assert res.processed_bars == 14
    assert held_sol_initially is True
    assert held_xrp_initially is True
    assert flattened_sol_at_delisting is True
    final_syms = {p.symbol for p in res.status.positions}
    assert "SOLUSDT" not in final_syms
    assert "XRPUSDT" not in final_syms
    with SQLiteAuditLedger(ledger_path, read_only=True) as ldg:
        fills = ldg.load_fills()
    assert any(f.symbol == "SOLUSDT" and f.reason == "force_flatten" for f in fills)
    assert any(f.symbol == "XRPUSDT" and f.reason == "force_flatten" for f in fills)
