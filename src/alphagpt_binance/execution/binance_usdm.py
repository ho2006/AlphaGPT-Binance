"""Pure-CPU authenticated Binance USD-M signed REST & listenKey gateway over outer seams."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlencode

from alphagpt_binance.data.models import DEFAULT_REST_BASE_URL
from alphagpt_binance.execution.broker import ExecutionError, OrderSide
from alphagpt_binance.execution.observability import redact_url
from alphagpt_binance.runtime.clock import Clock
from alphagpt_binance.runtime.http import (
    HttpMethod,
    HttpRequest,
    HttpResponse,
    HttpTransport,
    HttpTransportError,
)

_ENV_API_KEY = "BINANCE_API_KEY"
_ENV_API_SECRET = "BINANCE_API_SECRET"


class BinanceApiError(ExecutionError):
    """Structured error returned by a Binance USD-M authenticated endpoint."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: int | None,
        error_msg: str,
        url: str,
    ) -> None:
        self.status_code = int(status_code)
        self.error_code = error_code
        self.error_msg = error_msg
        self.url = redact_url(url)
        code_part = f" code={error_code}" if error_code is not None else ""
        super().__init__(
            f"Binance USD-M API error HTTP {self.status_code}{code_part} for {self.url}: "
            f"{error_msg}"
        )


@dataclass(frozen=True, slots=True)
class BinanceCredentials:
    """Environment-sourced Binance USD-M API credentials with redacted string representations."""

    api_key: str
    api_secret: str

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ExecutionError(
                f"Missing required environment variable {_ENV_API_KEY} for authenticated trading"
            )
        if not self.api_secret.strip():
            raise ExecutionError(
                f"Missing required environment variable {_ENV_API_SECRET} for authenticated trading"
            )
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "api_secret", self.api_secret.strip())

    def __repr__(self) -> str:
        return "BinanceCredentials(api_key='[REDACTED]', api_secret='[REDACTED]')"

    def __str__(self) -> str:
        return self.__repr__()


def load_binance_credentials(
    environ: Mapping[str, str] | None = None,
) -> BinanceCredentials:
    """Load Binance USD-M API credentials strictly from environment variables."""
    source: Mapping[str, str] = os.environ if environ is None else environ
    api_key = str(source.get(_ENV_API_KEY, "")).strip()
    if not api_key:
        raise ExecutionError(
            f"Missing required environment variable {_ENV_API_KEY}; "
            "credentials must be provided via environment variables and never CLI flags."
        )
    api_secret = str(source.get(_ENV_API_SECRET, "")).strip()
    if not api_secret:
        raise ExecutionError(
            f"Missing required environment variable {_ENV_API_SECRET}; "
            "credentials must be provided via environment variables and never CLI flags."
        )
    return BinanceCredentials(api_key=api_key, api_secret=api_secret)


@dataclass(frozen=True, slots=True)
class BinanceUsdmConfig:
    """Transport, signing, rate-limit, and retry configuration for Binance USD-M private calls."""

    rest_base_url: str = DEFAULT_REST_BASE_URL
    recv_window_ms: int = 5_000
    request_timeout_seconds: float = 15.0
    max_retries: int = 3
    initial_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0
    weight_soft_limit: int = 2_000

    def __post_init__(self) -> None:
        cleaned = self.rest_base_url.rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(
                f"BinanceUsdmConfig.rest_base_url must be http(s), got {self.rest_base_url!r}"
            )
        if self.recv_window_ms <= 0 or self.recv_window_ms > 60_000:
            raise ValueError(
                f"BinanceUsdmConfig.recv_window_ms must be in (0, 60000], got {self.recv_window_ms}"
            )
        if not math.isfinite(self.request_timeout_seconds) or self.request_timeout_seconds <= 0.0:
            raise ValueError("BinanceUsdmConfig.request_timeout_seconds must be > 0")
        if self.max_retries < 0:
            raise ValueError("BinanceUsdmConfig.max_retries must be >= 0")
        if not math.isfinite(self.initial_backoff_seconds) or self.initial_backoff_seconds < 0.0:
            raise ValueError("BinanceUsdmConfig.initial_backoff_seconds must be >= 0")
        if (
            not math.isfinite(self.max_backoff_seconds)
            or self.max_backoff_seconds < self.initial_backoff_seconds
        ):
            raise ValueError("BinanceUsdmConfig.max_backoff_seconds must be >= initial_backoff")
        if self.weight_soft_limit <= 0:
            raise ValueError("BinanceUsdmConfig.weight_soft_limit must be > 0")
        object.__setattr__(self, "rest_base_url", cleaned)


@dataclass(frozen=True, slots=True)
class ExchangePositionRisk:
    """Authoritative Binance USD-M per-contract position and margin mode snapshot."""

    symbol: str
    position_amt: float
    entry_price: float
    mark_price: float
    unrealized_profit: float
    margin_type: Literal["cross", "isolated"]
    isolated_margin: float
    leverage: int
    notional: float
    maint_margin: float
    position_side: str = "BOTH"


@dataclass(frozen=True, slots=True)
class ExchangeAccountState:
    """Authoritative Binance USD-M cross-margin account and position snapshot."""

    total_wallet_balance: float
    total_unrealized_profit: float
    total_margin_balance: float
    total_maint_margin: float
    available_balance: float
    multi_assets_margin: bool
    positions: Mapping[str, ExchangePositionRisk]
    update_time_ms: int


@dataclass(frozen=True, slots=True)
class ExchangeOrderResult:
    """Authoritative Binance USD-M order execution record."""

    symbol: str
    order_id: str
    client_order_id: str
    side: OrderSide
    status: str
    executed_qty: float
    orig_qty: float
    avg_price: float
    cum_quote: float
    reduce_only: bool
    update_time_ms: int
    commission: float = 0.0
    realized_pnl: float = 0.0
    has_fee_and_pnl: bool = False


@dataclass(frozen=True, slots=True)
class ExchangeUserTrade:
    """Authoritative Binance USD-M account trade fill record from `/fapi/v1/userTrades`."""

    trade_id: str
    order_id: str
    symbol: str
    side: OrderSide
    price: float
    qty: float
    quote_qty: float
    commission: float
    commission_asset: str
    realized_pnl: float
    time_ms: int


@dataclass(frozen=True, slots=True)
class ExchangeIncomeRecord:
    """Authoritative Binance USD-M Funding Settlement income ledger record."""

    tran_id: str
    symbol: str
    income_type: str
    income: float
    asset: str
    time_ms: int


def make_client_order_id(
    *,
    decision_bar_ms: int,
    symbol: str,
    leg: str = "open",
) -> str:
    """Generate a deterministic, Binance-compliant `newClientOrderId` (<= 36 chars)."""
    clean_sym = symbol.strip().upper()
    clean_leg = "".join(ch for ch in leg.lower() if ch.isalnum())[:4] or "ord"
    digest = hashlib.sha256(f"{int(decision_bar_ms)}:{clean_sym}:{clean_leg}".encode()).hexdigest()[
        :22
    ]
    return f"agpt_{clean_leg}_{digest}"


def format_exchange_quantity(quantity: float) -> str:
    """Format a positive decimal order quantity cleanly without scientific notation."""
    if not math.isfinite(quantity) or quantity <= 0.0:
        raise ValueError(f"Order quantity must be finite and > 0, got {quantity!r}")
    normalized = Decimal(str(quantity)).normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _parse_binance_error(response: HttpResponse) -> tuple[int | None, str]:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            raw_code = payload.get("code")
            code = int(raw_code) if raw_code is not None else None
            msg = str(payload.get("msg", "")).strip() or f"HTTP {response.status_code}"
            return code, msg
    except Exception:
        pass
    preview = response.body[:200].decode("utf-8", errors="replace").strip()
    return None, preview or f"HTTP {response.status_code}"


class BinanceUsdmGateway:
    """Authenticated Binance USD-M REST & listenKey gateway over outer HttpTransport + Clock."""

    def __init__(
        self,
        *,
        http: HttpTransport,
        clock: Clock,
        credentials: BinanceCredentials,
        config: BinanceUsdmConfig | None = None,
    ) -> None:
        self._http = http
        self._clock = clock
        self._credentials = credentials
        self._config = config if config is not None else BinanceUsdmConfig()
        self._last_used_weight_1m: int = 0

    @property
    def config(self) -> BinanceUsdmConfig:
        return self._config

    @property
    def last_used_weight_1m(self) -> int:
        return self._last_used_weight_1m

    def _update_weight_header(self, response: HttpResponse) -> None:
        raw_weight = response.header("X-MBX-USED-WEIGHT-1M")
        if raw_weight is None:
            return
        try:
            self._last_used_weight_1m = int(raw_weight)
        except ValueError:
            return

    def _retry_delay_seconds(self, *, attempt: int, response: HttpResponse | None = None) -> float:
        if response is not None:
            retry_after = response.header("Retry-After")
            if retry_after is not None:
                try:
                    parsed = float(retry_after)
                    if math.isfinite(parsed) and parsed >= 0.0:
                        return min(parsed, max(self._config.max_backoff_seconds, parsed))
                except ValueError:
                    pass
        delay = self._config.initial_backoff_seconds * (2**attempt)
        return float(min(delay, self._config.max_backoff_seconds))

    def _sign_params(self, params: Mapping[str, str]) -> dict[str, str]:
        signed: dict[str, str] = dict(params)
        signed["recvWindow"] = str(self._config.recv_window_ms)
        signed["timestamp"] = str(self._clock.now_ms())
        query = urlencode(list(signed.items()))
        signature = hmac.new(
            self._credentials.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        signed["signature"] = signature
        return signed

    def _request_json(
        self,
        method: HttpMethod,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        signed: bool = True,
        retryable: bool = True,
    ) -> Any:
        url = f"{self._config.rest_base_url}{path}"
        headers = {"X-MBX-APIKEY": self._credentials.api_key}
        attempts = (self._config.max_retries + 1) if retryable else 1

        if self._last_used_weight_1m >= self._config.weight_soft_limit:
            self._clock.sleep(self._config.initial_backoff_seconds)

        for attempt in range(attempts):
            req_params = self._sign_params(params or {}) if signed else dict(params or {})
            request = HttpRequest(
                method=method,
                url=url,
                params=req_params,
                headers=headers,
                timeout_seconds=self._config.request_timeout_seconds,
            )
            try:
                response = self._http.send(request)
            except HttpTransportError as exc:
                if retryable and attempt < attempts - 1:
                    self._clock.sleep(self._retry_delay_seconds(attempt=attempt))
                    continue
                raise HttpTransportError(
                    f"Binance USD-M transport error on {method} {path}: {redact_url(str(exc))}"
                ) from exc

            self._update_weight_header(response)

            if response.status_code in {418, 429} or response.status_code >= 500:
                if retryable and attempt < attempts - 1:
                    self._clock.sleep(self._retry_delay_seconds(attempt=attempt, response=response))
                    continue
                code, msg = _parse_binance_error(response)
                raise BinanceApiError(
                    status_code=response.status_code,
                    error_code=code,
                    error_msg=msg,
                    url=url,
                )

            if response.status_code >= 400:
                code, msg = _parse_binance_error(response)
                raise BinanceApiError(
                    status_code=response.status_code,
                    error_code=code,
                    error_msg=msg,
                    url=url,
                )

            if not response.body:
                return {}
            return response.json()

        raise ExecutionError(f"Exhausted retries for Binance USD-M {method} {path}")

    def get_position_mode(self) -> bool:
        """Query `GET /fapi/v1/positionSide/dual`; returns True if Hedge Mode, False if One-Way."""
        payload = self._request_json("GET", "/fapi/v1/positionSide/dual", signed=True)
        if not isinstance(payload, Mapping) or "dualSidePosition" not in payload:
            raise ExecutionError("Malformed /fapi/v1/positionSide/dual response")
        raw = payload["dualSidePosition"]
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() == "true"

    def set_leverage(self, symbol: str, leverage: int) -> int:
        """Configure per-contract leverage cap (`POST /fapi/v1/leverage`)."""
        if leverage < 1 or leverage > 125:
            raise ValueError(f"leverage must be in [1, 125], got {leverage}")
        payload = self._request_json(
            "POST",
            "/fapi/v1/leverage",
            params={"symbol": symbol.strip().upper(), "leverage": str(int(leverage))},
            signed=True,
            retryable=True,
        )
        if isinstance(payload, Mapping) and "leverage" in payload:
            return int(payload["leverage"])
        return int(leverage)

    def get_account_state(self) -> ExchangeAccountState:
        """Fetch authoritative balances & positions via `/fapi/v2/account` and `positionRisk`."""
        acct = self._request_json("GET", "/fapi/v2/account", signed=True)
        risk_rows = self._request_json("GET", "/fapi/v2/positionRisk", signed=True)
        if not isinstance(acct, Mapping):
            raise ExecutionError("Malformed /fapi/v2/account response")
        if not isinstance(risk_rows, list):
            raise ExecutionError("Malformed /fapi/v2/positionRisk response")

        acct_positions_by_sym: dict[str, Mapping[str, Any]] = {}
        raw_acct_positions = acct.get("positions", ())
        if isinstance(raw_acct_positions, list):
            for entry in raw_acct_positions:
                if isinstance(entry, Mapping) and "symbol" in entry:
                    acct_positions_by_sym[str(entry["symbol"]).upper()] = entry

        positions: dict[str, ExchangePositionRisk] = {}
        for row in risk_rows:
            if not isinstance(row, Mapping) or "symbol" not in row:
                continue
            sym = str(row["symbol"]).upper()
            acct_entry = acct_positions_by_sym.get(sym, {})
            raw_mt = str(row.get("marginType", "")).strip().lower()
            if not raw_mt:
                is_iso = bool(acct_entry.get("isolated", False))
                margin_type: Literal["cross", "isolated"] = "isolated" if is_iso else "cross"
            else:
                margin_type = "isolated" if raw_mt == "isolated" else "cross"

            pos_amt = float(row.get("positionAmt", acct_entry.get("positionAmt", 0.0)))
            entry_px = float(row.get("entryPrice", acct_entry.get("entryPrice", 0.0)))
            mark_px = float(row.get("markPrice", entry_px or 0.0))
            upnl = float(row.get("unRealizedProfit", acct_entry.get("unrealizedProfit", 0.0)))
            notional = (
                float(row["notional"])
                if "notional" in row and row["notional"] not in (None, "")
                else pos_amt * mark_px
            )
            maint_margin = float(acct_entry.get("maintMargin", 0.0))
            positions[sym] = ExchangePositionRisk(
                symbol=sym,
                position_amt=pos_amt,
                entry_price=entry_px,
                mark_price=mark_px,
                unrealized_profit=upnl,
                margin_type=margin_type,
                isolated_margin=float(row.get("isolatedMargin", 0.0)),
                leverage=int(float(row.get("leverage", acct_entry.get("leverage", 1)))),
                notional=notional,
                maint_margin=maint_margin,
                position_side=str(row.get("positionSide", "BOTH")).upper(),
            )

        for sym, acct_entry in acct_positions_by_sym.items():
            if sym in positions:
                continue
            pos_amt = float(acct_entry.get("positionAmt", 0.0))
            entry_px = float(acct_entry.get("entryPrice", 0.0))
            upnl = float(acct_entry.get("unrealizedProfit", 0.0))
            is_iso = bool(acct_entry.get("isolated", False))
            positions[sym] = ExchangePositionRisk(
                symbol=sym,
                position_amt=pos_amt,
                entry_price=entry_px,
                mark_price=entry_px,
                unrealized_profit=upnl,
                margin_type="isolated" if is_iso else "cross",
                isolated_margin=0.0,
                leverage=int(float(acct_entry.get("leverage", 1))),
                notional=pos_amt * entry_px,
                maint_margin=float(acct_entry.get("maintMargin", 0.0)),
                position_side=str(acct_entry.get("positionSide", "BOTH")).upper(),
            )

        return ExchangeAccountState(
            total_wallet_balance=float(acct.get("totalWalletBalance", 0.0)),
            total_unrealized_profit=float(acct.get("totalUnrealizedProfit", 0.0)),
            total_margin_balance=float(
                acct.get(
                    "totalMarginBalance",
                    float(acct.get("totalWalletBalance", 0.0))
                    + float(acct.get("totalUnrealizedProfit", 0.0)),
                )
            ),
            total_maint_margin=float(acct.get("totalMaintMargin", 0.0)),
            available_balance=float(acct.get("availableBalance", 0.0)),
            multi_assets_margin=bool(acct.get("multiAssetsMargin", False)),
            positions=MappingProxyType(positions),
            update_time_ms=int(acct.get("updateTime", self._clock.now_ms())),
        )

    def get_funding_income(
        self,
        *,
        start_time_ms: int,
        end_time_ms: int | None = None,
        symbol: str | None = None,
        limit: int = 1000,
    ) -> tuple[ExchangeIncomeRecord, ...]:
        """Fetch settled `FUNDING_FEE` income records via `GET /fapi/v1/income`."""
        params: dict[str, str] = {
            "incomeType": "FUNDING_FEE",
            "startTime": str(max(0, int(start_time_ms))),
            "limit": str(min(max(1, int(limit)), 1000)),
        }
        if end_time_ms is not None:
            params["endTime"] = str(int(end_time_ms))
        if symbol is not None:
            params["symbol"] = symbol.strip().upper()
        payload = self._request_json("GET", "/fapi/v1/income", params=params, signed=True)
        if not isinstance(payload, list):
            raise ExecutionError("Malformed /fapi/v1/income response")
        records: list[ExchangeIncomeRecord] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            sym = str(item.get("symbol", "")).upper()
            if not sym:
                continue
            records.append(
                ExchangeIncomeRecord(
                    tran_id=str(item.get("tranId", "")),
                    symbol=sym,
                    income_type=str(item.get("incomeType", "FUNDING_FEE")),
                    income=float(item.get("income", 0.0)),
                    asset=str(item.get("asset", "USDT")).upper(),
                    time_ms=int(item.get("time", 0)),
                )
            )
        records.sort(key=lambda r: (r.time_ms, r.symbol, r.tran_id))
        return tuple(records)

    def _parse_order_result(
        self,
        payload: Mapping[str, Any],
        *,
        fallback_symbol: str,
        fallback_side: OrderSide,
        fallback_reduce_only: bool,
        fallback_client_order_id: str,
    ) -> ExchangeOrderResult:
        raw_side = str(payload.get("side", fallback_side)).upper()
        side: OrderSide = "BUY" if raw_side == "BUY" else "SELL"
        executed_qty = float(payload.get("executedQty", 0.0))
        orig_qty = float(payload.get("origQty", executed_qty))
        avg_price = float(payload.get("avgPrice", 0.0))
        cum_quote = float(payload.get("cumQuote", 0.0))
        if avg_price <= 0.0 and executed_qty > 0.0 and cum_quote > 0.0:
            avg_price = cum_quote / executed_qty
        elif cum_quote <= 0.0 and executed_qty > 0.0 and avg_price > 0.0:
            cum_quote = executed_qty * avg_price
        raw_ro = payload.get("reduceOnly", fallback_reduce_only)
        reduce_only = raw_ro if isinstance(raw_ro, bool) else str(raw_ro).lower() == "true"
        has_fee_and_pnl = ("commission" in payload) and ("realizedPnl" in payload)
        return ExchangeOrderResult(
            symbol=str(payload.get("symbol", fallback_symbol)).upper(),
            order_id=str(payload.get("orderId", "")),
            client_order_id=str(payload.get("clientOrderId", fallback_client_order_id)),
            side=side,
            status=str(payload.get("status", "")).upper(),
            executed_qty=executed_qty,
            orig_qty=orig_qty,
            avg_price=avg_price,
            cum_quote=cum_quote,
            reduce_only=reduce_only,
            update_time_ms=int(payload.get("updateTime", self._clock.now_ms())),
            commission=float(payload.get("commission", 0.0)),
            realized_pnl=float(payload.get("realizedPnl", 0.0)),
            has_fee_and_pnl=has_fee_and_pnl,
        )

    def get_order_trades(
        self,
        *,
        symbol: str,
        order_id: str,
    ) -> tuple[ExchangeUserTrade, ...]:
        """Fetch authoritative per-trade commission & realizedPnl via `GET /fapi/v1/userTrades`."""
        clean_sym = symbol.strip().upper()
        payload = self._request_json(
            "GET",
            "/fapi/v1/userTrades",
            params={"symbol": clean_sym, "orderId": str(order_id)},
            signed=True,
            retryable=True,
        )
        if not isinstance(payload, list):
            raise ExecutionError("Malformed /fapi/v1/userTrades response")
        trades: list[ExchangeUserTrade] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            raw_side = str(item.get("side", "BUY")).upper()
            side: OrderSide = "BUY" if raw_side == "BUY" else "SELL"
            trades.append(
                ExchangeUserTrade(
                    trade_id=str(item.get("id", "")),
                    order_id=str(item.get("orderId", order_id)),
                    symbol=str(item.get("symbol", clean_sym)).upper(),
                    side=side,
                    price=float(item.get("price", 0.0)),
                    qty=float(item.get("qty", 0.0)),
                    quote_qty=float(item.get("quoteQty", 0.0)),
                    commission=float(item.get("commission", 0.0)),
                    commission_asset=str(item.get("commissionAsset", "USDT")).upper(),
                    realized_pnl=float(item.get("realizedPnl", 0.0)),
                    time_ms=int(item.get("time", 0)),
                )
            )
        trades.sort(key=lambda t: (t.time_ms, t.trade_id))
        return tuple(trades)

    def query_order(
        self,
        *,
        symbol: str,
        client_order_id: str,
    ) -> ExchangeOrderResult | None:
        """Query an order by deterministic `origClientOrderId`; returns None if not found."""
        clean_sym = symbol.strip().upper()
        try:
            payload = self._request_json(
                "GET",
                "/fapi/v1/order",
                params={"symbol": clean_sym, "origClientOrderId": client_order_id},
                signed=True,
                retryable=True,
            )
        except BinanceApiError as exc:
            if exc.error_code == -2013:
                return None
            raise
        if not isinstance(payload, Mapping):
            raise ExecutionError("Malformed /fapi/v1/order query response")
        raw_side = str(payload.get("side", "BUY")).upper()
        side: OrderSide = "BUY" if raw_side == "BUY" else "SELL"
        return self._parse_order_result(
            payload,
            fallback_symbol=clean_sym,
            fallback_side=side,
            fallback_reduce_only=False,
            fallback_client_order_id=client_order_id,
        )

    def submit_market_order(
        self,
        *,
        symbol: str,
        side: OrderSide,
        quantity: float,
        reduce_only: bool,
        client_order_id: str,
    ) -> ExchangeOrderResult:
        """Submit a market order using deterministic `newClientOrderId` and timeout recovery."""
        clean_sym = symbol.strip().upper()
        params: dict[str, str] = {
            "symbol": clean_sym,
            "side": side,
            "type": "MARKET",
            "quantity": format_exchange_quantity(quantity),
            "newClientOrderId": client_order_id,
            "newOrderRespType": "RESULT",
        }
        if reduce_only:
            params["reduceOnly"] = "true"

        attempts = self._config.max_retries + 1
        for attempt in range(attempts):
            try:
                payload = self._request_json(
                    "POST",
                    "/fapi/v1/order",
                    params=params,
                    signed=True,
                    retryable=False,
                )
            except HttpTransportError:
                # Ambiguous transport outcome: query exchange by deterministic client_order_id
                # before retrying so we never submit a duplicate fill.
                recovered = self.query_order(symbol=clean_sym, client_order_id=client_order_id)
                if recovered is not None:
                    return recovered
                if attempt < attempts - 1:
                    self._clock.sleep(self._retry_delay_seconds(attempt=attempt))
                    continue
                raise
            except BinanceApiError as exc:
                if exc.status_code in {418, 429} or exc.status_code >= 500:
                    recovered = self.query_order(symbol=clean_sym, client_order_id=client_order_id)
                    if recovered is not None:
                        return recovered
                    if attempt < attempts - 1:
                        self._clock.sleep(self._retry_delay_seconds(attempt=attempt))
                        continue
                if exc.error_code == -4116:
                    # Duplicate clientOrderId: fetch existing order authoritatively.
                    recovered = self.query_order(symbol=clean_sym, client_order_id=client_order_id)
                    if recovered is not None:
                        return recovered
                raise

            if not isinstance(payload, Mapping):
                raise ExecutionError("Malformed /fapi/v1/order submission response")
            return self._parse_order_result(
                payload,
                fallback_symbol=clean_sym,
                fallback_side=side,
                fallback_reduce_only=reduce_only,
                fallback_client_order_id=client_order_id,
            )

        raise ExecutionError(
            f"Failed to submit market order {client_order_id} for {clean_sym} after retries"
        )

    def create_listen_key(self) -> str:
        """Create a private User Data Stream listenKey (`POST /fapi/v1/listenKey`)."""
        payload = self._request_json("POST", "/fapi/v1/listenKey", signed=False, retryable=True)
        if not isinstance(payload, Mapping) or not str(payload.get("listenKey", "")).strip():
            raise ExecutionError("Malformed /fapi/v1/listenKey response")
        return str(payload["listenKey"]).strip()

    def keepalive_listen_key(self, listen_key: str) -> None:
        """Extend an active private User Data Stream listenKey (`PUT /fapi/v1/listenKey`)."""
        self._request_json(
            "PUT",
            "/fapi/v1/listenKey",
            params={"listenKey": listen_key},
            signed=False,
            retryable=True,
        )

    def close_listen_key(self, listen_key: str) -> None:
        """Close an active private User Data Stream listenKey (`DELETE /fapi/v1/listenKey`)."""
        self._request_json(
            "DELETE",
            "/fapi/v1/listenKey",
            params={"listenKey": listen_key},
            signed=False,
            retryable=False,
        )
