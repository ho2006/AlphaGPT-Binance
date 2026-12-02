"""Outer public market stream seam for closed kline, mark price, and live BBO events."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class MarketStreamError(RuntimeError):
    """Raised when a public market stream transport fails or receives malformed frames."""


@dataclass(frozen=True, slots=True)
class BookTickerEvent:
    """Real-time best bid/offer (BBO) event from a public market stream."""

    symbol: str
    bid_price: float
    ask_price: float
    event_time_ms: int
    bid_qty: float = 0.0
    ask_qty: float = 0.0

    def __post_init__(self) -> None:
        cleaned = self.symbol.strip().upper()
        if not cleaned:
            raise ValueError("BookTickerEvent.symbol must be non-empty")
        for field_name in ("bid_price", "ask_price"):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"BookTickerEvent.{field_name} must be finite and > 0")
        if self.ask_price < self.bid_price:
            raise ValueError(
                f"BookTickerEvent.ask_price ({self.ask_price}) < bid_price ({self.bid_price})"
            )
        object.__setattr__(self, "symbol", cleaned)


@dataclass(frozen=True, slots=True)
class MarkPriceEvent:
    """Mark price, index price, and Funding Settlement rate update from a public stream."""

    symbol: str
    mark_price: float
    index_price: float
    funding_rate: float
    next_funding_time_ms: int
    event_time_ms: int

    def __post_init__(self) -> None:
        cleaned = self.symbol.strip().upper()
        if not cleaned:
            raise ValueError("MarkPriceEvent.symbol must be non-empty")
        if not math.isfinite(self.mark_price) or self.mark_price <= 0.0:
            raise ValueError(f"MarkPriceEvent.mark_price must be > 0, got {self.mark_price!r}")
        if not math.isfinite(self.index_price) or self.index_price <= 0.0:
            raise ValueError(f"MarkPriceEvent.index_price must be > 0, got {self.index_price!r}")
        if not math.isfinite(self.funding_rate):
            raise ValueError(
                f"MarkPriceEvent.funding_rate must be finite, got {self.funding_rate!r}"
            )
        object.__setattr__(self, "symbol", cleaned)


@dataclass(frozen=True, slots=True)
class ClosedKlineEvent:
    """Closed 1-hour kline bar emitted at a Decision Bar boundary."""

    symbol: str
    open_time_ms: int
    close_time_ms: int
    decision_bar_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    trade_count: int
    taker_buy_volume: float
    taker_buy_quote_volume: float
    event_time_ms: int

    def __post_init__(self) -> None:
        cleaned = self.symbol.strip().upper()
        if not cleaned:
            raise ValueError("ClosedKlineEvent.symbol must be non-empty")
        for field_name in ("open", "high", "low", "close"):
            val = float(getattr(self, field_name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"ClosedKlineEvent.{field_name} must be finite and > 0")
        object.__setattr__(self, "symbol", cleaned)


MarketStreamEvent = ClosedKlineEvent | MarkPriceEvent | BookTickerEvent


@runtime_checkable
class MarketStream(Protocol):
    """Outer public market stream boundary for live Binance USD-M feeds and test doubles."""

    def subscribe(self, symbols: Sequence[str]) -> None:
        """Register the contracts to observe on the public market stream."""
        ...

    def next_event(self, *, timeout_seconds: float | None = None) -> MarketStreamEvent | None:
        """Return the next public market event, or None on timeout or end of stream."""
        ...

    def close(self) -> None:
        """Release underlying stream resources cleanly."""
        ...


class InMemoryMarketStream:
    """Deterministic in-memory MarketStream test double for seam-level verification."""

    def __init__(self, events: Sequence[MarketStreamEvent] = ()) -> None:
        self._queue: deque[MarketStreamEvent] = deque(events)
        self._subscribed_symbols: tuple[str, ...] = ()
        self._closed: bool = False

    @property
    def subscribed_symbols(self) -> tuple[str, ...]:
        return self._subscribed_symbols

    @property
    def closed(self) -> bool:
        return self._closed

    def push(self, event: MarketStreamEvent) -> None:
        """Append an event to the in-memory stream queue."""
        self._queue.append(event)

    def subscribe(self, symbols: Sequence[str]) -> None:
        cleaned = tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
        self._subscribed_symbols = cleaned

    def next_event(self, *, timeout_seconds: float | None = None) -> MarketStreamEvent | None:
        del timeout_seconds
        if self._closed or not self._queue:
            return None
        return self._queue.popleft()

    def close(self) -> None:
        self._closed = True


def parse_binance_stream_message(
    raw: str | bytes | Mapping[str, Any],
) -> MarketStreamEvent | None:
    """Decode a Binance USD-M public WebSocket JSON message into a typed event.

    Supports combined-stream envelopes (`{"stream": ..., "data": ...}`) as well as raw
    single-stream payloads for `kline` (emitted strictly when `k.x is True`),
    `markPriceUpdate`, and `bookTicker`. Returns `None` for unclosed klines or
    unrecognized event types.
    """
    payload: Any
    if isinstance(raw, (str, bytes)):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MarketStreamError(f"Malformed stream JSON payload: {exc}") from exc
    else:
        payload = raw

    if not isinstance(payload, Mapping):
        raise MarketStreamError("Stream payload must be a JSON object")

    data = payload.get("data", payload)
    if not isinstance(data, Mapping):
        return None

    event_type = str(data.get("e", ""))
    if event_type == "kline":
        k = data.get("k")
        if not isinstance(k, Mapping) or not bool(k.get("x", False)):
            return None
        open_ms = int(k["t"])
        close_ms = int(k["T"])
        return ClosedKlineEvent(
            symbol=str(k.get("s", data.get("s", ""))),
            open_time_ms=open_ms,
            close_time_ms=close_ms,
            decision_bar_ms=close_ms + 1,
            open=float(k["o"]),
            high=float(k["h"]),
            low=float(k["l"]),
            close=float(k["c"]),
            volume=float(k["v"]),
            quote_volume=float(k["q"]),
            trade_count=int(k["n"]),
            taker_buy_volume=float(k["V"]),
            taker_buy_quote_volume=float(k["Q"]),
            event_time_ms=int(data.get("E", close_ms + 1)),
        )

    if event_type == "bookTicker":
        return BookTickerEvent(
            symbol=str(data["s"]),
            bid_price=float(data["b"]),
            ask_price=float(data["a"]),
            bid_qty=float(data.get("B", 0.0)),
            ask_qty=float(data.get("A", 0.0)),
            event_time_ms=int(data.get("E", data.get("T", 0))),
        )

    if event_type == "markPriceUpdate":
        return MarkPriceEvent(
            symbol=str(data["s"]),
            mark_price=float(data["p"]),
            index_price=float(data["i"]),
            funding_rate=float(data["r"]),
            next_funding_time_ms=int(data["T"]),
            event_time_ms=int(data.get("E", 0)),
        )

    return None
