"""Behavior tests for BinanceLiveBroker (Canary Mode & Live Mode), preflight, and recovery.

Exercises only the two pre-agreed outer seams from #1:
1. Outer network/clock seam (`Clock`, `HttpTransport`, `MarketStream`, `UserDataStream`, `environ`)
   backed by an in-memory Fake Binance USD-M Exchange.
2. Unified `Broker` protocol seam (`BinanceLiveBroker`).
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode, urlsplit

import pytest

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data import ContractSpec, DataEndpoints
from alphagpt_binance.execution.binance_usdm import (
    BinanceApiError,
    BinanceUsdmConfig,
    BinanceUsdmGateway,
    load_binance_credentials,
    make_client_order_id,
)
from alphagpt_binance.execution.broker import Broker, ExecutionError
from alphagpt_binance.execution.kill_switch import KillSwitchConfig
from alphagpt_binance.execution.ledger import SQLiteAuditLedger
from alphagpt_binance.execution.live_broker import (
    BinanceLiveBroker,
    CanaryCapExceededError,
    LiveBrokerConfig,
    PreflightViolationError,
)
from alphagpt_binance.execution.live_runner import (
    LiveRunConfig,
    run_live_trading,
)
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookConfig,
    WebhookNotifier,
)
from alphagpt_binance.factors import get_seed_factor
from alphagpt_binance.portfolio import FactorPortfolioConfig, FactorWeight, RiskEnvelopeConfig
from alphagpt_binance.runtime import (
    ClosedKlineEvent,
    HttpRequest,
    HttpResponse,
    HttpTransportError,
    InMemoryHttpTransport,
    InMemoryMarketStream,
    InMemoryUserDataStream,
    ManualClock,
    UserAccountUpdateEvent,
    UserDataStream,
    UserListenKeyExpiredEvent,
    UserOrderUpdateEvent,
    parse_binance_user_stream_message,
)

HOUR_MS = 3_600_000
BASE_URL = "https://fapi.binance.com"
TEST_API_KEY = "test_live_api_key_9f8e7d6c5b4a"
TEST_API_SECRET = "test_live_api_secret_1a2b3c4d5e6f7a8b"


def _json_response(
    payload: Any,
    *,
    url: str,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
) -> HttpResponse:
    merged_headers = {"Content-Type": "application/json", **dict(headers or {})}
    return HttpResponse(
        status_code=status_code,
        headers=merged_headers,
        body=json.dumps(payload).encode("utf-8"),
        url=url,
    )


@dataclass
class _FakePosition:
    symbol: str
    quantity: float = 0.0
    entry_price: float = 0.0
    margin_type: str = "cross"
    leverage: int = 3


@dataclass
class FakeBinanceUsdmExchange:
    """In-memory Fake Binance USD-M Exchange wired behind InMemoryHttpTransport."""

    api_key: str = TEST_API_KEY
    api_secret: str = TEST_API_SECRET
    dual_side_position: bool = False
    wallet_balance: float = 10_000.0
    taker_fee_rate: float = 0.0005
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
    mark_prices: dict[str, float] = field(
        default_factory=lambda: {
            "BTCUSDT": 50_000.0,
            "ETHUSDT": 2_500.0,
            "SOLUSDT": 100.0,
            "BNBUSDT": 500.0,
        }
    )
    bbo_prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    step_sizes: dict[str, float] = field(
        default_factory=lambda: {
            "BTCUSDT": 0.001,
            "ETHUSDT": 0.01,
            "SOLUSDT": 0.1,
            "BNBUSDT": 0.01,
        }
    )
    min_qtys: dict[str, float] = field(
        default_factory=lambda: {
            "BTCUSDT": 0.001,
            "ETHUSDT": 0.01,
            "SOLUSDT": 0.1,
            "BNBUSDT": 0.01,
        }
    )
    min_notionals: dict[str, float] = field(
        default_factory=lambda: {
            "BTCUSDT": 5.0,
            "ETHUSDT": 5.0,
            "SOLUSDT": 5.0,
            "BNBUSDT": 5.0,
        }
    )
    positions: dict[str, _FakePosition] = field(default_factory=dict)
    funding_income: list[dict[str, Any]] = field(default_factory=list)
    user_trades: list[dict[str, Any]] = field(default_factory=list)
    orders_by_client_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    submitted_orders: list[dict[str, Any]] = field(default_factory=list)
    leverage_calls: list[tuple[str, int]] = field(default_factory=list)
    webhook_requests: list[dict[str, Any]] = field(default_factory=list)
    listen_keys_created: list[str] = field(default_factory=list)
    listen_keys_kept_alive: list[str] = field(default_factory=list)
    listen_keys_closed: list[str] = field(default_factory=list)
    # Fault injection knobs (configured externally at the Fake Exchange boundary):
    rate_limit_failures_remaining: int = 0
    retry_after_header: str = "2"
    used_weight_1m: int = 50
    ambiguous_timeout_on_first_order: bool = False
    order_reject_code: int | None = None
    order_reject_msg: str = "Order rejected by fake exchange"
    crash_after_orders: int | None = None
    latest_market_time_ms: int = HOUR_MS
    _order_seq: int = 1000
    _trade_seq: int = 5000
    _ambiguous_fired: bool = False

    def __post_init__(self) -> None:
        for sym in self.symbols:
            if sym not in self.positions:
                self.positions[sym] = _FakePosition(symbol=sym)
            if sym not in self.bbo_prices:
                px = self.mark_prices[sym]
                self.bbo_prices[sym] = (px * 0.9999, px * 1.0001)

    def _verify_signature(self, request: HttpRequest) -> HttpResponse | None:
        key = request.headers.get("X-MBX-APIKEY")
        if key != self.api_key:
            return _json_response(
                {"code": -2015, "msg": "Invalid API-key, IP, or permissions for action."},
                url=request.url,
                status_code=401,
            )
        sig = request.params.get("signature")
        if not sig or "timestamp" not in request.params:
            return _json_response(
                {"code": -1022, "msg": "Signature for this request is not valid."},
                url=request.url,
                status_code=400,
            )
        unsigned_items = [(k, v) for k, v in request.params.items() if k != "signature"]
        query = urlencode(unsigned_items)
        expected_sig = hmac.new(
            self.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return _json_response(
                {"code": -1022, "msg": "Signature for this request is not valid."},
                url=request.url,
                status_code=400,
            )
        return None

    def _apply_fill(
        self,
        *,
        symbol: str,
        side: str,
        quantity: float,
        reduce_only: bool,
        client_order_id: str,
        now_ms: int,
    ) -> dict[str, Any]:
        pos = self.positions.setdefault(symbol, _FakePosition(symbol=symbol))
        bid, ask = self.bbo_prices[symbol]
        exec_price = ask if side == "BUY" else bid
        signed_qty = quantity if side == "BUY" else -quantity
        if reduce_only:
            if abs(pos.quantity) <= 1e-12 or pos.quantity * signed_qty > 0:
                raise BinanceApiError(
                    status_code=400,
                    error_code=-2022,
                    error_msg="ReduceOnly Order is rejected.",
                    url="/fapi/v1/order",
                )
            if abs(signed_qty) > abs(pos.quantity) + 1e-9:
                signed_qty = -pos.quantity
                quantity = abs(signed_qty)

        realized_pnl = 0.0
        old_qty = pos.quantity
        new_qty = old_qty + signed_qty
        if abs(old_qty) <= 1e-12:
            pos.quantity = new_qty
            pos.entry_price = exec_price
        elif old_qty * signed_qty > 0:
            total_cost = abs(old_qty) * pos.entry_price + quantity * exec_price
            pos.quantity = new_qty
            pos.entry_price = total_cost / abs(new_qty)
        else:
            closed = min(abs(old_qty), quantity)
            direction = 1.0 if old_qty > 0 else -1.0
            realized_pnl = closed * (exec_price - pos.entry_price) * direction
            if abs(new_qty) <= 1e-12:
                pos.quantity = 0.0
                pos.entry_price = 0.0
            elif old_qty * new_qty > 0:
                pos.quantity = new_qty
            else:
                pos.quantity = new_qty
                pos.entry_price = exec_price

        notional = quantity * exec_price
        fee = notional * self.taker_fee_rate
        self.wallet_balance += realized_pnl - fee

        self._order_seq += 1
        self._trade_seq += 1
        # Real Binance USD-M POST/GET /fapi/v1/order omits commission & realizedPnl;
        # exact fee and realizedPnl are served via signed GET /fapi/v1/userTrades.
        order = {
            "orderId": self._order_seq,
            "symbol": symbol,
            "status": "FILLED",
            "clientOrderId": client_order_id,
            "price": "0",
            "avgPrice": f"{exec_price:.8f}",
            "origQty": f"{quantity:.8f}",
            "executedQty": f"{quantity:.8f}",
            "cumQuote": f"{notional:.8f}",
            "side": side,
            "type": "MARKET",
            "reduceOnly": reduce_only,
            "updateTime": now_ms,
        }
        self.user_trades.append(
            {
                "id": self._trade_seq,
                "orderId": self._order_seq,
                "symbol": symbol,
                "side": side,
                "price": f"{exec_price:.8f}",
                "qty": f"{quantity:.8f}",
                "quoteQty": f"{notional:.8f}",
                "commission": f"{fee:.8f}",
                "commissionAsset": "USDT",
                "realizedPnl": f"{realized_pnl:.8f}",
                "time": now_ms,
            }
        )
        self.orders_by_client_id[client_order_id] = order
        self.submitted_orders.append(order)
        return order

    def handle(self, request: HttpRequest) -> HttpResponse:
        parsed = urlsplit(request.url)
        path = parsed.path

        if parsed.netloc.startswith("hooks.") or "webhook" in parsed.netloc:
            payload = json.loads(request.body.decode("utf-8")) if request.body else {}
            self.webhook_requests.append(
                {
                    "url": request.url,
                    "headers": dict(request.headers),
                    "payload": payload,
                }
            )
            return _json_response({"ok": True}, url=request.url)

        weight_headers = {"X-MBX-USED-WEIGHT-1M": str(self.used_weight_1m)}

        if self.rate_limit_failures_remaining > 0 and path.startswith("/fapi/"):
            self.rate_limit_failures_remaining -= 1
            return _json_response(
                {"code": -1003, "msg": "Too many requests."},
                url=request.url,
                status_code=429,
                headers={**weight_headers, "Retry-After": self.retry_after_header},
            )

        if path == "/fapi/v1/listenKey":
            if request.headers.get("X-MBX-APIKEY") != self.api_key:
                return _json_response(
                    {"code": -2015, "msg": "Invalid API-key"},
                    url=request.url,
                    status_code=401,
                )
            if request.method == "POST":
                lk = f"fake_listen_key_{len(self.listen_keys_created) + 1}"
                self.listen_keys_created.append(lk)
                return _json_response({"listenKey": lk}, url=request.url, headers=weight_headers)
            if request.method == "PUT":
                self.listen_keys_kept_alive.append(request.params.get("listenKey", ""))
                return _json_response({}, url=request.url, headers=weight_headers)
            if request.method == "DELETE":
                self.listen_keys_closed.append(request.params.get("listenKey", ""))
                return _json_response({}, url=request.url, headers=weight_headers)

        # Public endpoints
        if path == "/fapi/v1/fundingInfo":
            rows = [{"symbol": sym, "fundingIntervalHours": 8} for sym in self.symbols]
            return _json_response(rows, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/exchangeInfo":
            sym_entries = []
            for sym in self.symbols:
                sym_entries.append(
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
                                "stepSize": str(self.step_sizes[sym]),
                                "minQty": str(self.min_qtys[sym]),
                            },
                            {
                                "filterType": "MIN_NOTIONAL",
                                "notional": str(self.min_notionals[sym]),
                            },
                        ],
                    }
                )
            return _json_response({"symbols": sym_entries}, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/leverageBracket":
            return _json_response([], url=request.url, status_code=401, headers=weight_headers)

        if path in {
            "/fapi/v1/klines",
            "/fapi/v1/markPriceKlines",
            "/fapi/v1/indexPriceKlines",
            "/fapi/v1/premiumIndexKlines",
        }:
            sym = request.params.get("symbol", request.params.get("pair", "BTCUSDT"))
            start_ms = int(request.params.get("startTime", "0"))
            end_ms = int(request.params.get("endTime", str(start_ms + HOUR_MS)))
            base_px = self.mark_prices.get(sym, 100.0)
            # Distinct monotonic slopes per symbol so momentum_24h produces clear cross-sectional
            # long/short signals across all 4 contracts!
            slope_map = {
                "BTCUSDT": 0.004,
                "ETHUSDT": 0.002,
                "SOLUSDT": -0.002,
                "BNBUSDT": -0.004,
            }
            slope = slope_map.get(sym, 0.0)
            kline_rows: list[list[Any]] = []
            cur = (start_ms // HOUR_MS) * HOUR_MS
            idx = 0
            while cur <= end_ms:
                bar_idx = cur // HOUR_MS
                factor = max(0.2, 1.0 + slope * (bar_idx % 48))
                px = base_px * factor
                if path == "/fapi/v1/premiumIndexKlines":
                    o = h = low_v = c = 0.0001
                else:
                    o = px * 0.999
                    h = px * 1.002
                    low_v = px * 0.998
                    c = px
                kline_rows.append(
                    [
                        cur,
                        f"{o:.6f}",
                        f"{h:.6f}",
                        f"{low_v:.6f}",
                        f"{c:.6f}",
                        "1000.0",
                        cur + HOUR_MS - 1,
                        f"{1000.0 * px:.2f}",
                        500,
                        "500.0",
                        f"{500.0 * px:.2f}",
                        "0",
                    ]
                )
                cur += HOUR_MS
                idx += 1
                if idx >= 1000:
                    break
            if kline_rows:
                self.latest_market_time_ms = max(
                    self.latest_market_time_ms, int(kline_rows[-1][6]) + 1
                )
            return _json_response(kline_rows, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/fundingRate":
            return _json_response([], url=request.url, headers=weight_headers)

        if path == "/fapi/v1/ticker/bookTicker":
            rows = [
                {
                    "symbol": sym,
                    "bidPrice": f"{self.bbo_prices[sym][0]:.8f}",
                    "bidQty": "10.0",
                    "askPrice": f"{self.bbo_prices[sym][1]:.8f}",
                    "askQty": "10.0",
                    "time": self.latest_market_time_ms,
                }
                for sym in self.symbols
            ]
            return _json_response(rows, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/premiumIndex":
            rows = [
                {
                    "symbol": sym,
                    "markPrice": f"{self.mark_prices[sym]:.8f}",
                    "indexPrice": f"{self.mark_prices[sym]:.8f}",
                    "lastFundingRate": "0.0001",
                    "nextFundingTime": 8 * HOUR_MS,
                    "time": self.latest_market_time_ms,
                }
                for sym in self.symbols
            ]
            return _json_response(rows, url=request.url, headers=weight_headers)

        # Authenticated signed endpoints
        auth_err = self._verify_signature(request)
        if auth_err is not None:
            return auth_err

        if path == "/fapi/v1/positionSide/dual" and request.method == "GET":
            return _json_response(
                {"dualSidePosition": self.dual_side_position},
                url=request.url,
                headers=weight_headers,
            )

        if path == "/fapi/v1/leverage" and request.method == "POST":
            sym = request.params["symbol"]
            lev = int(request.params["leverage"])
            self.positions.setdefault(sym, _FakePosition(symbol=sym)).leverage = lev
            self.leverage_calls.append((sym, lev))
            return _json_response(
                {"symbol": sym, "leverage": lev, "maxNotionalValue": "1000000"},
                url=request.url,
                headers=weight_headers,
            )

        if path == "/fapi/v1/marginType" and request.method == "POST":
            sym = request.params["symbol"]
            mt = request.params["marginType"].lower()
            target = "cross" if mt == "crossed" else "isolated"
            pos = self.positions.setdefault(sym, _FakePosition(symbol=sym))
            if pos.margin_type == target:
                return _json_response(
                    {"code": -4046, "msg": "No need to change margin type."},
                    url=request.url,
                    status_code=400,
                    headers=weight_headers,
                )
            pos.margin_type = target
            return _json_response(
                {"code": 200, "msg": "success"}, url=request.url, headers=weight_headers
            )

        if path == "/fapi/v2/account" and request.method == "GET":
            total_upnl = 0.0
            total_mm = 0.0
            pos_list = []
            for sym, pos in sorted(self.positions.items()):
                mark = self.mark_prices.get(sym, pos.entry_price or 1.0)
                upnl = pos.quantity * (mark - pos.entry_price) if abs(pos.quantity) > 1e-12 else 0.0
                notional = pos.quantity * mark
                mm = abs(notional) * 0.025
                total_upnl += upnl
                total_mm += mm
                pos_list.append(
                    {
                        "symbol": sym,
                        "positionAmt": f"{pos.quantity:.8f}",
                        "entryPrice": f"{pos.entry_price:.8f}",
                        "unrealizedProfit": f"{upnl:.8f}",
                        "maintMargin": f"{mm:.8f}",
                        "isolated": pos.margin_type == "isolated",
                        "leverage": str(pos.leverage),
                        "positionSide": "BOTH",
                    }
                )
            return _json_response(
                {
                    "totalWalletBalance": f"{self.wallet_balance:.8f}",
                    "totalUnrealizedProfit": f"{total_upnl:.8f}",
                    "totalMarginBalance": f"{self.wallet_balance + total_upnl:.8f}",
                    "totalMaintMargin": f"{total_mm:.8f}",
                    "availableBalance": f"{self.wallet_balance + total_upnl - total_mm:.8f}",
                    "multiAssetsMargin": False,
                    "updateTime": int(request.params["timestamp"]),
                    "positions": pos_list,
                },
                url=request.url,
                headers=weight_headers,
            )

        if path == "/fapi/v2/positionRisk" and request.method == "GET":
            rows = []
            for sym, pos in sorted(self.positions.items()):
                mark = self.mark_prices.get(sym, pos.entry_price or 1.0)
                upnl = pos.quantity * (mark - pos.entry_price) if abs(pos.quantity) > 1e-12 else 0.0
                notional = pos.quantity * mark
                rows.append(
                    {
                        "symbol": sym,
                        "positionAmt": f"{pos.quantity:.8f}",
                        "entryPrice": f"{pos.entry_price:.8f}",
                        "markPrice": f"{mark:.8f}",
                        "unRealizedProfit": f"{upnl:.8f}",
                        "marginType": pos.margin_type,
                        "isolatedMargin": "0.0",
                        "leverage": str(pos.leverage),
                        "notional": f"{notional:.8f}",
                        "positionSide": "BOTH",
                    }
                )
            return _json_response(rows, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/income" and request.method == "GET":
            inc_start_ms = int(request.params.get("startTime", "0"))
            inc_end_ms: int | None = (
                int(request.params["endTime"]) if "endTime" in request.params else None
            )
            req_sym = request.params.get("symbol")
            filtered = [
                row
                for row in self.funding_income
                if int(row["time"]) >= inc_start_ms
                and (inc_end_ms is None or int(row["time"]) <= inc_end_ms)
                and (req_sym is None or row["symbol"] == req_sym)
            ]
            return _json_response(filtered, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/userTrades" and request.method == "GET":
            req_sym = request.params.get("symbol", "").upper()
            req_order_id = request.params.get("orderId")
            matched_trades = [
                tr
                for tr in self.user_trades
                if tr["symbol"] == req_sym
                and (req_order_id is None or str(tr["orderId"]) == str(req_order_id))
            ]
            return _json_response(matched_trades, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/order" and request.method == "GET":
            cid = request.params.get("origClientOrderId", "")
            existing = self.orders_by_client_id.get(cid)
            if existing is None:
                return _json_response(
                    {"code": -2013, "msg": "Order does not exist."},
                    url=request.url,
                    status_code=400,
                    headers=weight_headers,
                )
            return _json_response(existing, url=request.url, headers=weight_headers)

        if path == "/fapi/v1/order" and request.method == "POST":
            if self.order_reject_code is not None:
                return _json_response(
                    {"code": self.order_reject_code, "msg": self.order_reject_msg},
                    url=request.url,
                    status_code=400,
                    headers=weight_headers,
                )
            sym = request.params["symbol"]
            side = request.params["side"]
            qty = float(request.params["quantity"])
            reduce_only = request.params.get("reduceOnly", "false").lower() == "true"
            cid = request.params["newClientOrderId"]
            now_ms = int(request.params["timestamp"])

            if cid in self.orders_by_client_id:
                return _json_response(
                    {"code": -4116, "msg": "ClientOrderId is duplicated."},
                    url=request.url,
                    status_code=400,
                    headers=weight_headers,
                )

            try:
                order = self._apply_fill(
                    symbol=sym,
                    side=side,
                    quantity=qty,
                    reduce_only=reduce_only,
                    client_order_id=cid,
                    now_ms=now_ms,
                )
            except BinanceApiError as exc:
                return _json_response(
                    {"code": exc.error_code, "msg": exc.error_msg},
                    url=request.url,
                    status_code=exc.status_code,
                    headers=weight_headers,
                )

            if self.ambiguous_timeout_on_first_order and not self._ambiguous_fired:
                self._ambiguous_fired = True
                # Order ALREADY filled on Binance matching engine, but network dropped response!
                raise HttpTransportError("Simulated read timeout after exchange matched order")

            if (
                self.crash_after_orders is not None
                and len(self.submitted_orders) >= self.crash_after_orders
            ):
                raise RuntimeError("Simulated mid-rebalance process crash")

            return _json_response(order, url=request.url, headers=weight_headers)

        raise AssertionError(f"Unhandled FakeBinanceUsdmExchange route: {request.method} {path}")


def test_credentials_load_only_from_environ_and_redact_repr() -> None:
    with pytest.raises(ExecutionError, match="BINANCE_API_KEY"):
        load_binance_credentials({})

    with pytest.raises(ExecutionError, match="BINANCE_API_SECRET"):
        load_binance_credentials({"BINANCE_API_KEY": TEST_API_KEY})

    creds = load_binance_credentials(
        {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}
    )
    assert creds.api_key == TEST_API_KEY
    assert creds.api_secret == TEST_API_SECRET
    assert TEST_API_KEY not in repr(creds)
    assert TEST_API_SECRET not in repr(creds)
    assert TEST_API_KEY not in str(creds)
    assert TEST_API_SECRET not in str(creds)


def test_signed_gateway_signs_hmac_retries_rate_limit_and_recovers_ambiguous_order() -> None:
    clock = ManualClock(datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange(
        rate_limit_failures_remaining=1,
        retry_after_header="3",
        ambiguous_timeout_on_first_order=True,
    )
    http = InMemoryHttpTransport(exchange.handle)
    creds = load_binance_credentials(
        {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}
    )
    gateway = BinanceUsdmGateway(
        http=http,
        clock=clock,
        credentials=creds,
        config=BinanceUsdmConfig(rest_base_url=BASE_URL),
    )

    # 1. Signed GET hits 429 with Retry-After=3, sleeps via ManualClock, and succeeds on retry.
    t0 = clock.now_ms()
    is_dual = gateway.get_position_mode()
    assert is_dual is False
    assert clock.now_ms() - t0 == 3_000
    assert gateway.last_used_weight_1m == 50

    # 2. Ambiguous network timeout on POST /fapi/v1/order resolves via origClientOrderId lookup
    #    without submitting a duplicate order!
    cid = make_client_order_id(decision_bar_ms=HOUR_MS, symbol="BTCUSDT", leg="open")
    assert len(cid) <= 36
    assert cid == make_client_order_id(decision_bar_ms=HOUR_MS, symbol="BTCUSDT", leg="open")

    order = gateway.submit_market_order(
        symbol="BTCUSDT",
        side="BUY",
        quantity=0.05,
        reduce_only=False,
        client_order_id=cid,
    )
    assert order.status == "FILLED"
    assert order.client_order_id == cid
    assert order.executed_qty == pytest.approx(0.05)
    assert len(exchange.submitted_orders) == 1
    assert exchange.positions["BTCUSDT"].quantity == pytest.approx(0.05)

    # 3. listenKey lifecycle (POST -> PUT -> DELETE)
    lk = gateway.create_listen_key()
    gateway.keepalive_listen_key(lk)
    gateway.close_listen_key(lk)
    assert exchange.listen_keys_created == [lk]
    assert exchange.listen_keys_kept_alive == [lk]
    assert exchange.listen_keys_closed == [lk]


def test_user_data_stream_outer_seam_parses_order_account_and_expiry_messages() -> None:
    order_msg = {
        "e": "ORDER_TRADE_UPDATE",
        "E": HOUR_MS,
        "o": {
            "s": "BTCUSDT",
            "c": "agpt_open_1",
            "i": 1001,
            "S": "BUY",
            "X": "FILLED",
            "o": "MARKET",
            "R": False,
            "z": "0.05",
            "ap": "50005.0",
            "n": "1.25",
            "rp": "0.0",
        },
    }
    parsed_order = parse_binance_user_stream_message(order_msg)
    assert isinstance(parsed_order, UserOrderUpdateEvent)
    assert parsed_order.symbol == "BTCUSDT"
    assert parsed_order.executed_qty == pytest.approx(0.05)

    acct_msg = {
        "e": "ACCOUNT_UPDATE",
        "E": HOUR_MS + 100,
        "a": {
            "B": [{"a": "USDT", "wb": "9998.75"}],
            "P": [{"s": "BTCUSDT", "pa": "0.05", "ep": "50005.0"}],
        },
    }
    parsed_acct = parse_binance_user_stream_message(acct_msg)
    assert isinstance(parsed_acct, UserAccountUpdateEvent)
    assert parsed_acct.wallet_balances["USDT"] == pytest.approx(9998.75)
    assert parsed_acct.positions["BTCUSDT"] == pytest.approx((0.05, 50005.0))

    expired = parse_binance_user_stream_message({"e": "listenKeyExpired", "E": HOUR_MS + 200})
    assert isinstance(expired, UserListenKeyExpiredEvent)

    stream = InMemoryUserDataStream([parsed_order, parsed_acct, expired])
    assert isinstance(stream, UserDataStream)
    stream.connect("lk_1")
    assert stream.listen_key == "lk_1"
    assert stream.next_event() == parsed_order
    assert stream.next_event() == parsed_acct
    assert stream.next_event() == expired
    assert stream.next_event() is None
    stream.close()
    assert stream.closed is True


def _make_specs(exchange: FakeBinanceUsdmExchange) -> dict[str, ContractSpec]:
    specs: dict[str, ContractSpec] = {}
    for sym in exchange.symbols:
        specs[sym] = ContractSpec(
            symbol=sym,
            pair=sym,
            contract_type="PERPETUAL",
            status="TRADING",
            base_asset=sym.removesuffix("USDT"),
            quote_asset="USDT",
            margin_asset="USDT",
            onboard_date_ms=0,
            delivery_date_ms=4_133_404_800_000,
            price_precision=2,
            quantity_precision=3,
            tick_size=0.01,
            step_size=exchange.step_sizes[sym],
            min_qty=exchange.min_qtys[sym],
            min_notional=exchange.min_notionals[sym],
            maint_margin_percent=2.5,
            required_margin_percent=5.0,
            funding_interval_hours=8,
            metadata_source="exchange_info",
            synced_at_ms=HOUR_MS,
        )
    return specs


def _make_seed_portfolio() -> FactorPortfolioConfig:
    return FactorPortfolioConfig(
        name="live_test_portfolio",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
    )


def _make_live_broker(
    exchange: FakeBinanceUsdmExchange,
    *,
    clock: ManualClock,
    ledger: SQLiteAuditLedger,
    mode: str = "live",
    log_stream: io.StringIO | None = None,
    config: LiveBrokerConfig | None = None,
) -> tuple[BinanceLiveBroker, InMemoryHttpTransport]:
    http = InMemoryHttpTransport(exchange.handle)
    creds = load_binance_credentials(
        {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}
    )
    gateway = BinanceUsdmGateway(
        http=http,
        clock=clock,
        credentials=creds,
        config=BinanceUsdmConfig(rest_base_url=BASE_URL),
    )
    mode_lit: Literal["canary", "live"] = "canary" if mode == "canary" else "live"
    logger = StructuredJsonLogger(
        clock=clock,
        mode=mode_lit,
        stream=log_stream if log_stream is not None else io.StringIO(),
    )
    notifier = WebhookNotifier(
        http=http,
        clock=clock,
        config=WebhookConfig(provider="generic", url="https://hooks.example.test/alerts"),
        logger=logger,
    )
    broker_cfg = config if config is not None else LiveBrokerConfig(mode=mode_lit)
    broker = BinanceLiveBroker(
        gateway=gateway,
        http=http,
        clock=clock,
        specs=_make_specs(exchange),
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        config=broker_cfg,
        ledger=ledger,
        logger=logger,
        notifier=notifier,
    )
    return broker, http


@pytest.mark.parametrize(
    ("fault_kind", "expected_fragment"),
    [
        ("hedge_mode", "Hedge Mode"),
        ("isolated_margin", "Isolated"),
        ("unmanaged_manual_position", "Unmanaged manual position"),
    ],
)
def test_preflight_refuses_hedge_mode_isolated_margin_and_unmanaged_manual_positions(
    tmp_path: Path,
    fault_kind: str,
    expected_fragment: str,
) -> None:
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange()
    if fault_kind == "hedge_mode":
        exchange.dual_side_position = True
    elif fault_kind == "isolated_margin":
        exchange.positions["ETHUSDT"].margin_type = "isolated"
    elif fault_kind == "unmanaged_manual_position":
        exchange.positions["BTCUSDT"].quantity = 0.25
        exchange.positions["BTCUSDT"].entry_price = 49_500.0

    log_stream = io.StringIO()
    with SQLiteAuditLedger(tmp_path / "live.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(
            exchange,
            clock=clock,
            ledger=ledger,
            mode="live",
            log_stream=log_stream,
        )
        assert isinstance(broker, Broker)

        with pytest.raises(PreflightViolationError) as exc_info:
            broker.run_preflight()

    assert expected_fragment.lower() in str(exc_info.value).lower()
    # Zero orders submitted and zero leverage mutations performed on violation.
    assert exchange.submitted_orders == []
    assert exchange.leverage_calls == []
    # Urgent Webhook alert dispatched and structured JSON logged without secrets.
    assert len(exchange.webhook_requests) == 1
    alert = exchange.webhook_requests[0]["payload"]
    assert alert["event"] == "preflight_failed"
    assert alert["severity"] == "critical"
    assert TEST_API_KEY not in json.dumps(alert)
    assert TEST_API_SECRET not in json.dumps(alert)

    log_text = log_stream.getvalue()
    assert "preflight_failed" in log_text
    assert TEST_API_KEY not in log_text
    assert TEST_API_SECRET not in log_text


def test_preflight_passes_dedicated_one_way_cross_account_and_configures_leverage(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange()
    with SQLiteAuditLedger(tmp_path / "live.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(
            exchange,
            clock=clock,
            ledger=ledger,
            mode="live",
            config=LiveBrokerConfig(mode="live", symbol_leverage_cap=4),
        )
        report = broker.run_preflight()

    assert report.passed is True
    assert report.one_way_mode is True
    assert report.cross_margin_verified is True
    assert report.unmanaged_positions == ()
    assert set(report.configured_leverage.keys()) == set(exchange.symbols)
    assert all(lev == 4 for lev in report.configured_leverage.values())
    assert len(exchange.leverage_calls) == len(exchange.symbols)
    assert exchange.submitted_orders == []
    assert exchange.webhook_requests == []


def test_live_broker_rebalances_add_reduce_reversal_filters_and_funding_authoritatively(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    # Set higher min_notional on BNBUSDT to verify min_notional skip on tiny target.
    exchange.min_notionals["BNBUSDT"] = 100.0
    exchange.funding_income.append(
        {
            "tranId": "fund_1",
            "symbol": "BTCUSDT",
            "incomeType": "FUNDING_FEE",
            "income": "-1.25",
            "asset": "USDT",
            "time": 2 * HOUR_MS,
        }
    )

    with SQLiteAuditLedger(tmp_path / "live.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(exchange, clock=clock, ledger=ledger, mode="live")
        broker.run_preflight()

        # Bar 1: Open long BTC (+0.20 => 2000 / 50000 = 0.040), short ETH (-0.20 => -0.80),
        # tiny BNB (+0.005 => 50 USDT < 100 minNotional -> skipped).
        r1 = broker.execute_target_exposures(
            HOUR_MS,
            {"BTCUSDT": 0.20, "ETHUSDT": -0.20, "BNBUSDT": 0.005},
        )
        assert r1.skipped_min_notional == ("BNBUSDT",)
        assert len(r1.fills) == 2
        by_sym_1 = {f.symbol: f for f in r1.fills}
        assert by_sym_1["BTCUSDT"].side == "BUY"
        assert by_sym_1["BTCUSDT"].quantity == pytest.approx(0.04)
        assert by_sym_1["BTCUSDT"].reduce_only is False
        assert by_sym_1["ETHUSDT"].side == "SELL"
        assert by_sym_1["ETHUSDT"].quantity == pytest.approx(0.80)
        assert by_sym_1["ETHUSDT"].reduce_only is False
        assert broker.reconcile().in_sync is True

        # Bar 2: Funding Settlement from Binance income endpoint (deduplicated on repeat).
        clock.advance(3600.0)
        exchange.wallet_balance -= 1.25
        f_events = broker.settle_funding(2 * HOUR_MS, ())
        assert len(f_events) == 1
        assert f_events[0].cash_flow == pytest.approx(-1.25)
        assert broker.settle_funding(2 * HOUR_MS, ()) == ()

        # Bar 2 rebalance: Add BTC (+0.30), partially reduce ETH (-0.10 -> reduceOnly=True).
        r2 = broker.execute_target_exposures(
            2 * HOUR_MS,
            {"BTCUSDT": 0.30, "ETHUSDT": -0.10},
        )
        assert len(r2.fills) == 2
        by_sym_2 = {f.symbol: f for f in r2.fills}
        assert by_sym_2["BTCUSDT"].side == "BUY"
        assert by_sym_2["BTCUSDT"].reduce_only is False
        assert by_sym_2["ETHUSDT"].side == "BUY"
        assert by_sym_2["ETHUSDT"].reduce_only is True
        assert broker.reconcile().in_sync is True

        # Bar 3: Reverse BTC (+0.30 -> -0.15) into reduceOnly SELL close + non-reduceOnly SELL open,
        # and flatten ETH completely (reduceOnly BUY).
        clock.advance(3600.0)
        r3 = broker.execute_target_exposures(
            3 * HOUR_MS,
            {"BTCUSDT": -0.15, "ETHUSDT": 0.0},
        )
        btc_legs = [f for f in r3.fills if f.symbol == "BTCUSDT"]
        eth_legs = [f for f in r3.fills if f.symbol == "ETHUSDT"]
        assert len(btc_legs) == 2
        assert btc_legs[0].side == "SELL" and btc_legs[0].reduce_only is True
        assert btc_legs[1].side == "SELL" and btc_legs[1].reduce_only is False
        assert len(eth_legs) == 1
        assert eth_legs[0].side == "BUY" and eth_legs[0].reduce_only is True
        assert exchange.positions["BTCUSDT"].quantity < 0.0
        assert abs(exchange.positions["ETHUSDT"].quantity) <= 1e-12
        assert broker.reconcile().in_sync is True


def test_live_broker_slippage_guard_skips_divergent_bbo_and_dispatches_alert(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    # Push BTCUSDT ask 2.0% above mark price (exceeds 0.5% slippage guard), keep ETHUSDT tight.
    exchange.bbo_prices["BTCUSDT"] = (49_995.0, 51_000.0)

    log_stream = io.StringIO()
    with SQLiteAuditLedger(tmp_path / "live.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(
            exchange,
            clock=clock,
            ledger=ledger,
            mode="live",
            log_stream=log_stream,
            config=LiveBrokerConfig(mode="live", max_bbo_mark_deviation=0.005),
        )
        broker.run_preflight()

        result = broker.execute_target_exposures(
            HOUR_MS,
            {"BTCUSDT": 0.20, "ETHUSDT": -0.20},
        )

    assert [f.symbol for f in result.fills] == ["ETHUSDT"]
    assert abs(exchange.positions["BTCUSDT"].quantity) <= 1e-12
    assert len(broker.last_slippage_skips) == 1
    assert broker.last_slippage_skips[0].symbol == "BTCUSDT"
    assert broker.last_slippage_skips[0].deviation == pytest.approx(0.02)
    assert any(
        req["payload"]["event"] == "slippage_guard_skipped" for req in exchange.webhook_requests
    )
    assert "slippage_guard_skipped" in log_stream.getvalue()


def test_canary_mode_strictly_refuses_orders_exceeding_notional_caps(
    tmp_path: Path,
) -> None:
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 0, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=1_000.0)

    with SQLiteAuditLedger(tmp_path / "canary.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="canary",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=1_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(
            exchange,
            clock=clock,
            ledger=ledger,
            mode="canary",
            config=LiveBrokerConfig(
                mode="canary",
                canary_max_order_notional=60.0,
                canary_max_total_notional=100.0,
            ),
        )
        broker.run_preflight()

        # 1. Per-order cap breach (0.20 * 1000 = 200 USDT > 60 USDT) -> refused, ZERO orders!
        with pytest.raises(CanaryCapExceededError):
            broker.execute_target_exposures(HOUR_MS, {"SOLUSDT": 0.20})
        assert exchange.submitted_orders == []
        assert any(
            req["payload"]["event"] == "canary_cap_exceeded" for req in exchange.webhook_requests
        )

        # 2. Within per-order cap (50 USDT each) but combined 150 USDT > 100 total cap -> refused!
        with pytest.raises(CanaryCapExceededError):
            broker.execute_target_exposures(
                HOUR_MS,
                {"SOLUSDT": 0.05, "ETHUSDT": 0.05, "BNBUSDT": -0.05},
            )
        assert exchange.submitted_orders == []

        # 3. Within both caps (50 USDT + 50 USDT = 100 USDT) -> executes cleanly!
        ok_res = broker.execute_target_exposures(
            HOUR_MS,
            {"SOLUSDT": 0.05, "BNBUSDT": -0.05},
        )
        assert len(ok_res.fills) == 2
        assert broker.reconcile().in_sync is True


def _make_live_portfolio_4_contracts() -> FactorPortfolioConfig:
    return FactorPortfolioConfig(
        name="live_4_contract_momentum",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        rebalance_cadence_hours=1,
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=0.8,
            max_gross_leverage=1.0,
            max_single_exposure=0.25,
            no_trade_band=0.01,
        ),
    )


def test_mid_rebalance_crash_recovery_completes_only_remaining_legs_and_preserves_peak_equity(
    tmp_path: Path,
) -> None:
    # Start at t = 40h so momentum_24h has full 24h warmup history.
    bar_ms = 40 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0, crash_after_orders=2)
    ledger_path = tmp_path / "live_recovery.sqlite"
    portfolio = _make_live_portfolio_4_contracts()
    environ = {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}

    # Pre-seed a historical peak_equity (12,000 USDT > current 10,000 USDT) in SQLite before crash.
    with SQLiteAuditLedger(ledger_path) as pre_ledger:
        pre_ledger.initialize_or_load(
            mode="live",
            portfolio_config=portfolio,
            initial_equity=12_000.0,
            now_ms=bar_ms - HOUR_MS,
        )

    # Run 1: Crashes halfway through 4-contract rebalance (2 legs filled on exchange, 2 left).
    http_1 = InMemoryHttpTransport(exchange.handle)
    live_cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        once=True,
        max_bars=1,
        broker=LiveBrokerConfig(mode="live", symbol_leverage_cap=3),
        webhook=WebhookConfig(provider="generic", url="https://hooks.example.test/alerts"),
    )
    with pytest.raises(RuntimeError, match="Simulated mid-rebalance process crash"):
        run_live_trading(
            portfolio,
            live_cfg,
            http=http_1,
            clock=clock,
            environ=environ,
        )

    assert len(exchange.submitted_orders) == 2
    open_after_crash = {
        sym: pos.quantity for sym, pos in exchange.positions.items() if abs(pos.quantity) > 1e-12
    }
    assert len(open_after_crash) == 2

    with SQLiteAuditLedger(ledger_path, read_only=True) as check_ledger:
        crashed_state = check_ledger.load_state()
        assert crashed_state is not None
        assert crashed_state.last_decision_bar_ms == 0
        assert crashed_state.in_progress_decision_bar_ms == bar_ms
        assert crashed_state.peak_equity == pytest.approx(12_000.0)
        in_prog = check_ledger.load_in_progress_rebalance()
        assert in_prog is not None
        assert in_prog.decision_bar_ms == bar_ms

    # Run 2: Process restarts cleanly (crash fault cleared).
    exchange.crash_after_orders = None
    http_2 = InMemoryHttpTransport(exchange.handle)
    user_stream = InMemoryUserDataStream()
    result = run_live_trading(
        portfolio,
        live_cfg,
        http=http_2,
        clock=clock,
        environ=environ,
        user_stream=user_stream,
    )

    assert result.processed_bars == 1
    assert result.reconciliation.in_sync is True
    # Only the 2 remaining legs were submitted on restart -> 4 orders total, ZERO duplicates!
    assert len(exchange.submitted_orders) == 4
    assert len({o["symbol"] for o in exchange.submitted_orders}) == 4
    # First 2 legs were NOT doubled!
    for sym, qty_before_restart in open_after_crash.items():
        assert exchange.positions[sym].quantity == pytest.approx(qty_before_restart)
    # Historical peak_equity preserved across crash & restart!
    assert result.status.peak_equity == pytest.approx(12_000.0)
    assert result.status.drawdown > 0.15
    assert result.status.last_decision_bar_ms == bar_ms
    assert result.status.in_progress_decision_bar_ms is None
    # All 4 fills (including leg 2 recovered from Binance) are audited without duplicates.
    with SQLiteAuditLedger(ledger_path, read_only=True) as audit_ledger:
        audited_fills = audit_ledger.load_fills()
    assert len(audited_fills) == 4
    assert len({f.symbol for f in audited_fills}) == 4
    # User data stream listenKey created and cleanly closed on exit.
    assert len(exchange.listen_keys_created) == 1
    assert exchange.listen_keys_closed == exchange.listen_keys_created
    assert user_stream.closed is True


def test_consecutive_order_rejections_trigger_kill_switch_and_urgent_alert(
    tmp_path: Path,
) -> None:
    bar1_ms = 40 * HOUR_MS
    bar2_ms = 41 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar1_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(
        wallet_balance=10_000.0,
        order_reject_code=-2019,
        order_reject_msg="Margin is insufficient.",
    )
    http = InMemoryHttpTransport(exchange.handle)
    stream = InMemoryMarketStream(
        [
            ClosedKlineEvent(
                symbol=sym,
                open_time_ms=b_ms - HOUR_MS,
                close_time_ms=b_ms - 1,
                decision_bar_ms=b_ms,
                open=exchange.mark_prices[sym],
                high=exchange.mark_prices[sym] * 1.001,
                low=exchange.mark_prices[sym] * 0.999,
                close=exchange.mark_prices[sym],
                volume=1000.0,
                quote_volume=1000.0 * exchange.mark_prices[sym],
                trade_count=100,
                taker_buy_volume=500.0,
                taker_buy_quote_volume=500.0 * exchange.mark_prices[sym],
                event_time_ms=b_ms,
            )
            for b_ms in (bar1_ms, bar2_ms)
            for sym in exchange.symbols
        ]
    )
    ledger_path = tmp_path / "live_ks_reject.sqlite"
    portfolio = _make_live_portfolio_4_contracts()
    cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        broker=LiveBrokerConfig(mode="live"),
        kill_switch=KillSwitchConfig(
            max_consecutive_order_failures=2,
            flatten_on_kill_switch=False,
        ),
        webhook=WebhookConfig(provider="generic", url="https://hooks.example.test/alerts"),
    )
    result = run_live_trading(
        portfolio,
        cfg,
        http=http,
        clock=clock,
        market_stream=stream,
        environ={"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET},
    )

    assert result.status.kill_switch_active is True
    assert result.status.kill_switch_reason == "consecutive_order_failures"
    assert any(
        req["payload"]["event"] == "kill_switch_triggered"
        and req["payload"]["severity"] == "critical"
        for req in exchange.webhook_requests
    )


def test_persistent_reconciliation_mismatch_triggers_kill_switch_and_urgent_alert(
    tmp_path: Path,
) -> None:
    bar_ms = 40 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    orig_handle = exchange.handle

    # Inject external position drift on Binance right after the rebalance fills complete so
    # post-rebalance reconcile() observes an unexplained exchange discrepancy.
    drift_injected = False

    def _drifting_handle(req: HttpRequest) -> HttpResponse:
        nonlocal drift_injected
        resp = orig_handle(req)
        if (
            not drift_injected
            and req.method == "POST"
            and req.url.endswith("/fapi/v1/order")
            and len(exchange.submitted_orders) == 4
        ):
            drift_injected = True
            exchange.positions["BTCUSDT"].quantity += 0.5
        return resp

    http = InMemoryHttpTransport(_drifting_handle)
    ledger_path = tmp_path / "live_ks_recon.sqlite"
    portfolio = _make_live_portfolio_4_contracts()
    cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        once=True,
        max_bars=1,
        broker=LiveBrokerConfig(mode="live"),
        kill_switch=KillSwitchConfig(
            max_consecutive_reconciliation_mismatches=1,
            flatten_on_kill_switch=False,
        ),
        webhook=WebhookConfig(provider="generic", url="https://hooks.example.test/alerts"),
    )
    result = run_live_trading(
        portfolio,
        cfg,
        http=http,
        clock=clock,
        environ={"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET},
    )

    assert drift_injected is True
    assert result.status.kill_switch_active is True
    assert result.status.kill_switch_reason == "reconciliation_mismatch"
    assert any(
        req["payload"]["event"] == "kill_switch_triggered"
        and req["payload"]["severity"] == "critical"
        for req in exchange.webhook_requests
    )


def test_cli_trade_canary_and_live_run_pure_cpu_and_never_leak_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    bar_ms = 40 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 5_000) / 1000.0, tz=UTC))
    environ = {
        "BINANCE_API_KEY": TEST_API_KEY,
        "BINANCE_API_SECRET": TEST_API_SECRET,
    }

    # 1. Canary Mode end-to-end via CLI with small wallet (200 USDT) fitting canary caps.
    canary_exchange = FakeBinanceUsdmExchange(wallet_balance=200.0)
    canary_http = InMemoryHttpTransport(canary_exchange.handle)
    canary_ledger = tmp_path / "canary_cli.sqlite"
    canary_out = io.StringIO()
    canary_err = io.StringIO()
    canary_rc = run_cli(
        [
            "trade",
            "--mode",
            "canary",
            "--seed-factors",
            "momentum_24h",
            "--symbols",
            "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT",
            "--ledger",
            str(canary_ledger),
            "--warmup-bars",
            "30",
            "--cadence-hours",
            "1",
            "--max-gross-leverage",
            "0.8",
            "--max-single-exposure",
            "0.25",
            "--canary-max-order-notional",
            "60.0",
            "--canary-max-total-notional",
            "200.0",
            "--symbol-leverage-cap",
            "3",
            "--webhook-provider",
            "generic",
            "--webhook-url",
            "https://hooks.example.test/canary",
            "--log-json",
            "--once",
            "--max-bars",
            "1",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=canary_http, environ=environ),
        stdout=canary_out,
        stderr=canary_err,
    )
    assert canary_rc == 0, canary_err.getvalue()
    canary_payload = json.loads(canary_out.getvalue())
    assert canary_payload["mode"] == "canary"
    assert canary_payload["preflight"]["passed"] is True
    assert canary_payload["processed_bars"] == 1
    assert canary_payload["reconciliation"]["in_sync"] is True
    assert len(canary_exchange.submitted_orders) >= 2

    # Verify status CLI inspects the Canary Mode SQLite ledger cleanly.
    status_out = io.StringIO()
    status_err = io.StringIO()
    status_rc = run_cli(
        ["status", "--ledger", str(canary_ledger), "--json"],
        context=RuntimeContext(clock=clock, http=canary_http, environ=environ),
        stdout=status_out,
        stderr=status_err,
    )
    assert status_rc == 0, status_err.getvalue()
    status_payload = json.loads(status_out.getvalue())
    assert status_payload["mode"] == "canary"

    # 2. Live Mode end-to-end via CLI.
    live_exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    live_http = InMemoryHttpTransport(live_exchange.handle)
    live_ledger = tmp_path / "live_cli.sqlite"
    live_out = io.StringIO()
    live_err = io.StringIO()
    live_rc = run_cli(
        [
            "trade",
            "--mode",
            "live",
            "--seed-factors",
            "momentum_24h",
            "--symbols",
            "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT",
            "--ledger",
            str(live_ledger),
            "--warmup-bars",
            "30",
            "--cadence-hours",
            "1",
            "--max-gross-leverage",
            "0.8",
            "--max-single-exposure",
            "0.25",
            "--webhook-provider",
            "generic",
            "--webhook-url",
            "https://hooks.example.test/live",
            "--log-json",
            "--once",
            "--max-bars",
            "1",
            "--json",
        ],
        context=RuntimeContext(clock=clock, http=live_http, environ=environ),
        stdout=live_out,
        stderr=live_err,
    )
    assert live_rc == 0, live_err.getvalue()
    live_payload = json.loads(live_out.getvalue())
    assert live_payload["mode"] == "live"
    assert live_payload["preflight"]["passed"] is True
    assert live_payload["processed_bars"] == 1
    assert live_payload["reconciliation"]["in_sync"] is True

    # 3. Secret non-leakage audit across stdout, stderr/JSON logs, SQLite files, & Webhook payloads.
    for text_blob in (
        canary_out.getvalue(),
        canary_err.getvalue(),
        status_out.getvalue(),
        status_err.getvalue(),
        live_out.getvalue(),
        live_err.getvalue(),
        json.dumps(canary_exchange.webhook_requests),
        json.dumps(live_exchange.webhook_requests),
    ):
        assert TEST_API_KEY not in text_blob
        assert TEST_API_SECRET not in text_blob

    for db_file in (canary_ledger, live_ledger):
        raw_bytes = db_file.read_bytes()
        assert TEST_API_KEY.encode("utf-8") not in raw_bytes
        assert TEST_API_SECRET.encode("utf-8") not in raw_bytes

    assert sys.modules.get("torch") is None


def test_live_broker_reconciles_real_binance_order_fees_and_realized_pnl_via_user_trades(
    tmp_path: Path,
) -> None:
    """Real Binance /fapi/v1/order omits commission & realizedPnl; fetch via /fapi/v1/userTrades."""
    clock = ManualClock(datetime(2026, 3, 1, 1, 0, 5, tzinfo=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0, taker_fee_rate=0.0005)
    with SQLiteAuditLedger(tmp_path / "live_trades.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(
            exchange,
            clock=clock,
            ledger=ledger,
            mode="live",
            config=LiveBrokerConfig(
                mode="live",
                reconciliation_equity_tolerance_usdt=0.5,
                reconciliation_equity_tolerance_ratio=0.0001,
            ),
        )
        broker.run_preflight()

        # Open 0.1 BTC @ ~50,005 (notional ~5,000, fee ~2.5 USDT > 0.5 tol)
        r1 = broker.execute_target_exposures(HOUR_MS, {"BTCUSDT": 0.50})
        assert len(r1.fills) == 1
        assert r1.fills[0].fee > 2.0
        assert broker.reconcile().in_sync is True

        # Price rallies +10% (50,000 -> 55,000) -> closing realizes ~+500 USDT PnL + ~2.75 fee!
        exchange.mark_prices["BTCUSDT"] = 55_000.0
        exchange.bbo_prices["BTCUSDT"] = (54_995.0, 55_005.0)
        clock.advance(3600.0)
        r2 = broker.execute_target_exposures(2 * HOUR_MS, {"BTCUSDT": 0.0})
        assert len(r2.fills) == 1
        assert r2.fills[0].realized_pnl > 400.0
        assert r2.fills[0].fee > 2.0
        recon = broker.reconcile()
        assert recon.in_sync is True, recon.notes
        snap = broker.get_account_snapshot()
        assert snap.cumulative_realized_pnl == pytest.approx(r2.fills[0].realized_pnl, abs=1e-6)
        assert snap.cumulative_fees == pytest.approx(r1.fills[0].fee + r2.fills[0].fee, abs=1e-6)


def test_live_kill_switch_flatten_does_not_duplicate_fills_in_sqlite(tmp_path: Path) -> None:
    """Kill-Switch flatten with live on_fill persistence must store exact fill count in SQLite."""
    bar1_ms = 40 * HOUR_MS
    bar2_ms = 41 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar1_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    ledger_path = tmp_path / "live_ks_dedup.sqlite"
    portfolio = _make_live_portfolio_4_contracts()
    environ = {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}

    # Bar 1: Open 4 positions cleanly.
    cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        once=True,
        max_bars=1,
        broker=LiveBrokerConfig(mode="live"),
        kill_switch=KillSwitchConfig(
            drawdown_kill_threshold=0.25,
            flatten_on_kill_switch=True,
        ),
    )
    res1 = run_live_trading(
        portfolio,
        cfg,
        http=InMemoryHttpTransport(exchange.handle),
        clock=clock,
        environ=environ,
    )
    assert res1.processed_bars == 1
    open_fill_count = len(exchange.submitted_orders)
    assert open_fill_count == 4

    # Bar 2: Simulate 30% hard drawdown -> Kill-Switch triggers and flattens all 4 open positions.
    exchange.wallet_balance = 6_900.0
    clock.set_time(datetime.fromtimestamp((bar2_ms + 5_000) / 1000.0, tz=UTC))
    res2 = run_live_trading(
        portfolio,
        cfg,
        http=InMemoryHttpTransport(exchange.handle),
        clock=clock,
        environ=environ,
    )
    assert res2.status.kill_switch_active is True
    assert res2.status.kill_switch_reason == "hard_drawdown"
    assert res2.status.positions == ()
    assert len(exchange.submitted_orders) == 8

    # SQLite fills table must have EXACTLY 8 rows (4 opens + 4 flattens), ZERO duplicates!
    with SQLiteAuditLedger(ledger_path, read_only=True) as audit_ledger:
        all_fills = audit_ledger.load_fills()
    assert len(all_fills) == 8
    assert sum(1 for f in all_fills if f.reason == "kill_switch") == 4


def test_live_funding_grace_window_captures_post_hour_settlement_and_deduplicates(
    tmp_path: Path,
) -> None:
    """Binance FUNDING_FEE records arriving at bar_ms + 2345 ms must be captured & deduplicated."""
    bar_ms = 8 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 10_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    exchange.funding_income.append(
        {
            "tranId": "fund_post_boundary_1",
            "symbol": "BTCUSDT",
            "incomeType": "FUNDING_FEE",
            "income": "-2.75",
            "asset": "USDT",
            "time": bar_ms + 2_345,
        }
    )

    with SQLiteAuditLedger(tmp_path / "live_funding_grace.sqlite") as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=_make_seed_portfolio(),
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker, _http = _make_live_broker(exchange, clock=clock, ledger=ledger, mode="live")
        broker.run_preflight()

        exchange.wallet_balance -= 2.75
        events = broker.settle_funding(bar_ms, ())
        assert len(events) == 1
        assert events[0].symbol == "BTCUSDT"
        assert events[0].cash_flow == pytest.approx(-2.75)
        assert events[0].funding_time_ms == bar_ms
        assert broker.reconcile().in_sync is True

        # Repeating settle_funding on the same bar or next bar must NOT double-count!
        assert broker.settle_funding(bar_ms, ()) == ()
        clock.advance(3600.0)
        assert broker.settle_funding(bar_ms + HOUR_MS, ()) == ()


def test_mid_rebalance_crash_recovery_handles_reduction_reversal_and_restores_cumulative_fees_pnl(
    tmp_path: Path,
) -> None:
    """Crash recovery must check red/close/open legs and preserve exact cumulative fees & PnL."""
    bar1_ms = 40 * HOUR_MS
    bar2_ms = 41 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar1_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0, taker_fee_rate=0.0005)
    ledger_path = tmp_path / "live_recovery_legs.sqlite"
    portfolio = _make_live_portfolio_4_contracts()

    with SQLiteAuditLedger(ledger_path) as ledger:
        ledger.initialize_or_load(
            mode="live",
            portfolio_config=portfolio,
            initial_equity=10_000.0,
            now_ms=clock.now_ms(),
        )
        broker1, _ = _make_live_broker(exchange, clock=clock, ledger=ledger, mode="live")
        broker1.run_preflight()
        # Bar 1: Open BTC long (+0.30) and ETH short (-0.30).
        r1 = broker1.execute_target_exposures(bar1_ms, {"BTCUSDT": 0.30, "ETHUSDT": -0.30})
        assert len(r1.fills) == 2
        # Commit bar 1 to SQLite cleanly.
        from alphagpt_binance.execution.ledger import DecisionBarCommit

        ledger.commit_decision_bar(
            DecisionBarCommit(
                decision_bar_ms=bar1_ms,
                account=broker1.get_account_snapshot(),
                positions=broker1.get_positions(),
                fills=r1.fills,
                funding_events=(),
                attribution=None,
                rebalanced=True,
                bar_fees=sum(f.fee for f in r1.fills),
                bar_slippage_cost=sum(f.slippage_cost for f in r1.fills),
                bar_funding_pnl=0.0,
                bar_turnover=0.6,
                vol_scale=1.0,
                drawdown_scale=1.0,
                liquidation_clearance=0.0,
                prev_equity=broker1.get_account_snapshot().equity,
                lagged_returns=(),
                engine_state={},
                now_ms=clock.now_ms(),
                fill_order_ids=r1.fill_order_ids,
            )
        )

    # Bar 2: Reduce BTC (+0.30 -> +0.10, leg="red"), flatten ETH (-0.30 -> 0.0, leg="close").
    # Price moved so realized PnL is non-zero! Crash right after the 1st leg fills on Binance!
    exchange.mark_prices["BTCUSDT"] = 52_000.0
    exchange.bbo_prices["BTCUSDT"] = (51_995.0, 52_005.0)
    clock.set_time(datetime.fromtimestamp((bar2_ms + 5_000) / 1000.0, tz=UTC))
    exchange.crash_after_orders = len(exchange.submitted_orders) + 1  # crash after BTC "red" leg!

    with SQLiteAuditLedger(ledger_path) as ledger2:
        targets_bar2 = {"BTCUSDT": 0.10, "ETHUSDT": 0.0}
        ledger2.begin_rebalance(
            decision_bar_ms=bar2_ms,
            target_exposures=targets_bar2,
            now_ms=clock.now_ms(),
        )
        broker2, _ = _make_live_broker(exchange, clock=clock, ledger=ledger2, mode="live")
        broker2.run_preflight()
        with pytest.raises(RuntimeError, match="Simulated mid-rebalance process crash"):
            broker2.execute_target_exposures(bar2_ms, targets_bar2)

    assert len(exchange.submitted_orders) == 3  # 2 from bar1 + 1 BTC "red" leg from bar2
    btc_qty_after_crash = exchange.positions["BTCUSDT"].quantity

    # Restart cleanly (crash cleared): recover bar 2 -> MUST NOT re-submit BTC "red" leg!
    exchange.crash_after_orders = None
    with SQLiteAuditLedger(ledger_path) as ledger3:

        def _persist(fill: Any, ex_id: str, cl_id: str) -> None:
            ledger3.record_fill_if_new(
                fill,
                exchange_order_id=ex_id or None,
                client_order_id=cl_id or None,
                now_ms=clock.now_ms(),
            )

        http3 = InMemoryHttpTransport(exchange.handle)
        creds = load_binance_credentials(
            {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}
        )
        gw3 = BinanceUsdmGateway(
            http=http3,
            clock=clock,
            credentials=creds,
            config=BinanceUsdmConfig(rest_base_url=BASE_URL),
        )
        broker3 = BinanceLiveBroker(
            gateway=gw3,
            http=http3,
            clock=clock,
            specs=_make_specs(exchange),
            endpoints=DataEndpoints(rest_base_url=BASE_URL),
            config=LiveBrokerConfig(mode="live"),
            ledger=ledger3,
            on_fill=_persist,
        )
        state3 = ledger3.load_state()
        assert state3 is not None
        broker3.restore_accounting_state(
            decision_bar_ms=state3.last_decision_bar_ms,
            peak_equity=state3.peak_equity,
            cumulative_fees=state3.cumulative_fees,
            cumulative_slippage_cost=state3.cumulative_slippage_cost,
            cumulative_funding_pnl=state3.cumulative_funding_pnl,
            cumulative_realized_pnl=state3.cumulative_realized_pnl,
        )
        broker3.run_preflight()
        r2_rec = broker3.execute_target_exposures(
            bar2_ms,
            {"BTCUSDT": 0.10, "ETHUSDT": 0.0},
            recovering_in_progress=True,
        )
        assert len(exchange.submitted_orders) == 4  # Only ETH close leg submitted!
        assert exchange.positions["BTCUSDT"].quantity == pytest.approx(btc_qty_after_crash)
        assert abs(exchange.positions["ETHUSDT"].quantity) <= 1e-12
        assert len(r2_rec.fills) == 1 and r2_rec.fills[0].symbol == "ETHUSDT"
        assert broker3.reconcile().in_sync is True

        # Exact cumulative fees & realized PnL across ALL 4 trades!
        expected_total_fees = sum(float(tr["commission"]) for tr in exchange.user_trades)
        expected_total_rpnl = sum(float(tr["realizedPnl"]) for tr in exchange.user_trades)
        snap3 = broker3.get_account_snapshot()
        assert snap3.cumulative_fees == pytest.approx(expected_total_fees, abs=1e-6)
        assert snap3.cumulative_realized_pnl == pytest.approx(expected_total_rpnl, abs=1e-6)


def test_crash_recovery_after_next_decision_bar_closed_recovers_fills_and_rebalances_fresh_bar(
    tmp_path: Path,
) -> None:
    """Restarting AFTER T+1h has closed when bar T was in_progress must recover cleanly."""
    bar_t_ms = 40 * HOUR_MS
    bar_t1_ms = 41 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_t_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0, crash_after_orders=2)
    ledger_path = tmp_path / "live_recovery_next_bar.sqlite"
    portfolio = FactorPortfolioConfig(
        name="live_next_bar_recovery",
        factors=(FactorWeight(factor=get_seed_factor("momentum_24h"), weight=1.0),),
        rebalance_cadence_hours=4,  # T+1h is NOT a regular 4h cadence bar -> forces recovery check!
        risk_envelope=RiskEnvelopeConfig(
            base_gross_leverage=0.8,
            max_gross_leverage=1.0,
            max_single_exposure=0.25,
            no_trade_band=0.01,
        ),
    )
    environ = {"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET}

    live_cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        once=True,
        max_bars=1,
        broker=LiveBrokerConfig(mode="live"),
    )

    # Run 1 at bar T=40h (which IS a 4h cadence bar): crashes after 2 of 4 legs fill on exchange.
    with pytest.raises(RuntimeError, match="Simulated mid-rebalance process crash"):
        run_live_trading(
            portfolio,
            live_cfg,
            http=InMemoryHttpTransport(exchange.handle),
            clock=clock,
            environ=environ,
        )
    assert len(exchange.submitted_orders) == 2

    # Process stays down past T+1h (41h): restarts at 41h + 5s!
    exchange.crash_after_orders = None
    clock.set_time(datetime.fromtimestamp((bar_t1_ms + 5_000) / 1000.0, tz=UTC))
    result = run_live_trading(
        portfolio,
        live_cfg,
        http=InMemoryHttpTransport(exchange.handle),
        clock=clock,
        environ=environ,
    )

    assert result.processed_bars == 1
    assert result.bar_reports[0].decision_bar_ms == bar_t1_ms
    assert result.bar_reports[0].recovered_from_crash is True
    assert result.reconciliation.in_sync is True
    assert result.status.last_decision_bar_ms == bar_t1_ms
    assert result.status.in_progress_decision_bar_ms is None
    # All 4 contracts are now properly positioned (no half-rebalanced leftover state).
    assert len(result.status.positions) == 4
    # Pre-crash bar T fills AND bar T+1h fills are all audited in SQLite with exact cumulative fees!
    expected_total_fees = sum(float(tr["commission"]) for tr in exchange.user_trades)
    assert result.status.cumulative_fees == pytest.approx(expected_total_fees, abs=1e-6)
    with SQLiteAuditLedger(ledger_path, read_only=True) as audit_ledger:
        audited_fills = audit_ledger.load_fills()
    assert len(audited_fills) == len(exchange.submitted_orders)


def test_live_runner_consumes_user_data_stream_and_reconnects_on_listen_key_expired(
    tmp_path: Path,
) -> None:
    """Live runner must consume user_stream events, log them, and recreate listenKey on expiry."""
    bar_ms = 40 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 5_000) / 1000.0, tz=UTC))
    exchange = FakeBinanceUsdmExchange(wallet_balance=10_000.0)
    ledger_path = tmp_path / "live_user_stream.sqlite"
    portfolio = _make_live_portfolio_4_contracts()
    log_stream = io.StringIO()

    user_stream = InMemoryUserDataStream(
        [
            UserOrderUpdateEvent(
                symbol="BTCUSDT",
                client_order_id="agpt_open_test",
                exchange_order_id="1001",
                side="BUY",
                status="FILLED",
                order_type="MARKET",
                reduce_only=False,
                executed_qty=0.05,
                avg_price=50_005.0,
                commission=1.25,
                realized_pnl=0.0,
                event_time_ms=bar_ms,
            ),
            UserAccountUpdateEvent(
                event_time_ms=bar_ms + 10,
                wallet_balances={"USDT": 9_998.75},
                positions={"BTCUSDT": (0.05, 50_005.0)},
            ),
            UserListenKeyExpiredEvent(event_time_ms=bar_ms + 20),
        ]
    )

    cfg = LiveRunConfig(
        mode="live",
        ledger_path=ledger_path,
        symbols=exchange.symbols,
        endpoints=DataEndpoints(rest_base_url=BASE_URL),
        warmup_bars=30,
        once=True,
        max_bars=1,
        broker=LiveBrokerConfig(mode="live"),
    )
    result = run_live_trading(
        portfolio,
        cfg,
        http=InMemoryHttpTransport(exchange.handle),
        clock=clock,
        environ={"BINANCE_API_KEY": TEST_API_KEY, "BINANCE_API_SECRET": TEST_API_SECRET},
        user_stream=user_stream,
        log_stream=log_stream,
    )
    assert result.processed_bars == 1
    # Initial listenKey + re-created listenKey after UserListenKeyExpiredEvent!
    assert len(exchange.listen_keys_created) == 2
    assert user_stream.listen_key == exchange.listen_keys_created[1]
    assert exchange.listen_keys_closed == [exchange.listen_keys_created[1]]

    log_text = log_stream.getvalue()
    assert "user_stream_order_update" in log_text
    assert "user_stream_account_update" in log_text
    assert "user_stream_listen_key_expired" in log_text
