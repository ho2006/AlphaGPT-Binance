"""Outer public market stream seam for closed kline, mark price, and live BBO events."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import socket
import ssl
import struct
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

DEFAULT_WS_BASE_URL: str = "wss://fstream.binance.com"
_WS_MAGIC_GUID: str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_OP_CONTINUATION: int = 0x0
_WS_OP_TEXT: int = 0x1
_WS_OP_BINARY: int = 0x2
_WS_OP_CLOSE: int = 0x8
_WS_OP_PING: int = 0x9
_WS_OP_PONG: int = 0xA


class MarketStreamError(RuntimeError):
    """Raised when a public market stream transport fails or receives malformed frames."""


class _WebSocketClosedError(MarketStreamError):
    """Internal signal raised when the remote WebSocket peer closes or drops the TCP stream."""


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

    def __init__(
        self,
        events: Sequence[MarketStreamEvent] = (),
        *,
        stay_open: bool = False,
    ) -> None:
        self._queue: deque[MarketStreamEvent] = deque(events)
        self._subscribed_symbols: tuple[str, ...] = ()
        self._stay_open: bool = bool(stay_open)
        self._closed: bool = False

    @property
    def subscribed_symbols(self) -> tuple[str, ...]:
        return self._subscribed_symbols

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def is_exhausted(self) -> bool:
        """True when closed, or when a finite test stream has drained all queued events."""
        return self._closed or (not self._stay_open and not self._queue)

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


@dataclass(frozen=True, slots=True)
class UserOrderUpdateEvent:
    """Private user-data stream order execution update (`ORDER_TRADE_UPDATE`)."""

    symbol: str
    client_order_id: str
    exchange_order_id: str
    side: str
    status: str
    order_type: str
    reduce_only: bool
    executed_qty: float
    avg_price: float
    commission: float
    realized_pnl: float
    event_time_ms: int


@dataclass(frozen=True, slots=True)
class UserAccountUpdateEvent:
    """Private user-data stream balance and position update (`ACCOUNT_UPDATE`)."""

    event_time_ms: int
    wallet_balances: Mapping[str, float]
    positions: Mapping[str, tuple[float, float]]


@dataclass(frozen=True, slots=True)
class UserListenKeyExpiredEvent:
    """Private user-data stream notification that the current listenKey expired."""

    event_time_ms: int


UserDataStreamEvent = UserOrderUpdateEvent | UserAccountUpdateEvent | UserListenKeyExpiredEvent


@runtime_checkable
class UserDataStream(Protocol):
    """Outer private user-data stream boundary for authenticated Binance USD-M feeds."""

    def connect(self, listen_key: str) -> None:
        """Bind the stream session to an authenticated listenKey."""
        ...

    def next_event(self, *, timeout_seconds: float | None = None) -> UserDataStreamEvent | None:
        """Return the next private user-data event, or None on timeout or end of stream."""
        ...

    def close(self) -> None:
        """Close the private user-data stream cleanly."""
        ...


class InMemoryUserDataStream:
    """Deterministic in-memory UserDataStream test double for seam-level verification."""

    def __init__(self, events: Sequence[UserDataStreamEvent] = ()) -> None:
        self._queue: deque[UserDataStreamEvent] = deque(events)
        self._listen_key: str | None = None
        self._closed: bool = False

    @property
    def listen_key(self) -> str | None:
        return self._listen_key

    @property
    def closed(self) -> bool:
        return self._closed

    def push(self, event: UserDataStreamEvent) -> None:
        """Append an event to the in-memory private stream queue."""
        self._queue.append(event)

    def connect(self, listen_key: str) -> None:
        cleaned = listen_key.strip()
        if not cleaned:
            raise MarketStreamError("UserDataStream listen_key must be non-empty")
        self._listen_key = cleaned

    def next_event(self, *, timeout_seconds: float | None = None) -> UserDataStreamEvent | None:
        del timeout_seconds
        if self._closed or not self._queue:
            return None
        return self._queue.popleft()

    def close(self) -> None:
        self._closed = True


def parse_binance_user_stream_message(
    raw: str | bytes | Mapping[str, Any],
) -> UserDataStreamEvent | None:
    """Decode a Binance USD-M private User Data Stream JSON payload into a typed event."""
    payload: Any
    if isinstance(raw, (str, bytes)):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MarketStreamError(f"Malformed user stream JSON payload: {exc}") from exc
    else:
        payload = raw

    if not isinstance(payload, Mapping):
        raise MarketStreamError("User stream payload must be a JSON object")

    event_type = str(payload.get("e", ""))
    event_time_ms = int(payload.get("E", 0))

    if event_type == "ORDER_TRADE_UPDATE":
        order = payload.get("o")
        if not isinstance(order, Mapping):
            return None
        return UserOrderUpdateEvent(
            symbol=str(order.get("s", "")).upper(),
            client_order_id=str(order.get("c", "")),
            exchange_order_id=str(order.get("i", "")),
            side=str(order.get("S", "")).upper(),
            status=str(order.get("X", "")).upper(),
            order_type=str(order.get("o", "")).upper(),
            reduce_only=bool(order.get("R", False)),
            executed_qty=float(order.get("z", 0.0)),
            avg_price=float(order.get("ap", 0.0)),
            commission=float(order.get("n", 0.0)),
            realized_pnl=float(order.get("rp", 0.0)),
            event_time_ms=event_time_ms,
        )

    if event_type == "ACCOUNT_UPDATE":
        account_data = payload.get("a")
        if not isinstance(account_data, Mapping):
            return None
        balances: dict[str, float] = {}
        for item in account_data.get("B", ()):
            if isinstance(item, Mapping) and "a" in item:
                balances[str(item["a"]).upper()] = float(item.get("wb", 0.0))
        positions: dict[str, tuple[float, float]] = {}
        for item in account_data.get("P", ()):
            if isinstance(item, Mapping) and "s" in item:
                positions[str(item["s"]).upper()] = (
                    float(item.get("pa", 0.0)),
                    float(item.get("ep", 0.0)),
                )
        return UserAccountUpdateEvent(
            event_time_ms=event_time_ms,
            wallet_balances=balances,
            positions=positions,
        )

    if event_type == "listenKeyExpired":
        return UserListenKeyExpiredEvent(event_time_ms=event_time_ms)

    return None


class _StdlibWebSocketClient:
    """Minimal pure-Python stdlib RFC 6455 WebSocket client supporting `ws://` and `wss://`."""

    def __init__(
        self,
        *,
        connect_timeout_seconds: float = 10.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self._connect_timeout = float(connect_timeout_seconds)
        self._ssl_context = ssl_context
        self._sock: socket.socket | None = None
        self._buffer = bytearray()

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self, url: str) -> None:
        """Perform a TCP (+ optional TLS) connection and RFC 6455 HTTP Upgrade handshake."""
        self.close()
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in {"ws", "wss"}:
            raise MarketStreamError(f"Unsupported WebSocket scheme {parsed.scheme!r} in {url!r}")
        hostname = parsed.hostname
        if not hostname:
            raise MarketStreamError(f"WebSocket URL missing host: {url!r}")
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        default_port = 443 if scheme == "wss" else 80
        host_header = hostname if port == default_port else f"{hostname}:{port}"

        raw_sock: socket.socket | None = None
        try:
            raw_sock = socket.create_connection((hostname, port), timeout=self._connect_timeout)
            if scheme == "wss":
                ctx = (
                    self._ssl_context
                    if self._ssl_context is not None
                    else ssl.create_default_context()
                )
                sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=hostname)
            else:
                sock = raw_sock
            sock.settimeout(self._connect_timeout)

            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            expected_accept = base64.b64encode(
                hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            handshake = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "User-Agent: alphagpt-binance\r\n\r\n"
            ).encode("ascii")
            sock.sendall(handshake)

            raw_resp = bytearray()
            while b"\r\n\r\n" not in raw_resp:
                chunk = sock.recv(4096)
                if not chunk:
                    raise MarketStreamError("WebSocket closed during HTTP Upgrade handshake")
                raw_resp.extend(chunk)
                if len(raw_resp) > 65_536:
                    raise MarketStreamError("WebSocket Upgrade response header too large")

            sep_idx = raw_resp.index(b"\r\n\r\n")
            header_block = bytes(raw_resp[:sep_idx]).decode("latin-1")
            leftover = bytes(raw_resp[sep_idx + 4 :])
            lines = header_block.split("\r\n")
            if not lines or " 101 " not in f"{lines[0]} ":
                raise MarketStreamError(
                    f"WebSocket Upgrade rejected: {lines[0] if lines else 'empty response'}"
                )
            resp_headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    resp_headers[k.strip().lower()] = v.strip()
            if resp_headers.get("sec-websocket-accept") != expected_accept:
                raise MarketStreamError("WebSocket Upgrade Sec-WebSocket-Accept mismatch")

            self._sock = sock
            self._buffer = bytearray(leftover)
        except Exception as exc:
            if raw_sock is not None:
                with contextlib.suppress(OSError):
                    raw_sock.close()
            self._sock = None
            self._buffer.clear()
            if isinstance(exc, MarketStreamError):
                raise
            raise MarketStreamError(f"WebSocket connection failed: {exc}") from exc

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._sock is None:
            return
        mask_key = os.urandom(4)
        length = len(payload)
        b0 = 0x80 | (opcode & 0x0F)
        if length < 126:
            header = struct.pack("!BB", b0, 0x80 | length)
        elif length < 65_536:
            header = struct.pack("!BBH", b0, 0x80 | 126, length)
        else:
            header = struct.pack("!BBQ", b0, 0x80 | 127, length)
        masked_payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(header + mask_key + masked_payload)

    def _read_exact(
        self,
        n: int,
        *,
        timeout_seconds: float | None,
        allow_timeout_before_first_byte: bool,
    ) -> bytes | None:
        if n == 0:
            return b""
        if self._sock is None:
            raise _WebSocketClosedError("WebSocket is not connected")

        deadline = (
            (time.monotonic() + max(0.0, timeout_seconds)) if timeout_seconds is not None else None
        )
        while len(self._buffer) < n:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 and len(self._buffer) == 0 and allow_timeout_before_first_byte:
                    return None
                self._sock.settimeout(max(0.001, remaining) if remaining > 0.0 else 0.0)
            else:
                self._sock.settimeout(None)
            try:
                chunk = self._sock.recv(max(4096, n - len(self._buffer)))
            except (TimeoutError, BlockingIOError, ssl.SSLWantReadError):
                if allow_timeout_before_first_byte and len(self._buffer) == 0:
                    return None
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                continue
            except OSError as exc:
                raise _WebSocketClosedError(f"WebSocket read error: {exc}") from exc
            if not chunk:
                raise _WebSocketClosedError("WebSocket peer closed connection")
            self._buffer.extend(chunk)

        out = bytes(self._buffer[:n])
        del self._buffer[:n]
        return out

    def recv_text(self, *, timeout_seconds: float | None = None) -> str | None:
        """Receive one complete UTF-8 text message, handling fragmentation and control frames."""
        if self._sock is None:
            raise _WebSocketClosedError("WebSocket is not connected")

        deadline = (
            (time.monotonic() + max(0.0, timeout_seconds)) if timeout_seconds is not None else None
        )
        fragments: list[bytes] = []
        assembling_text = False

        while True:
            rem: float | None = None
            if deadline is not None:
                rem = max(0.0, deadline - time.monotonic())
            hdr = self._read_exact(
                2,
                timeout_seconds=rem,
                allow_timeout_before_first_byte=not assembling_text,
            )
            if hdr is None:
                return None

            fin = bool(hdr[0] & 0x80)
            opcode = hdr[0] & 0x0F
            masked = bool(hdr[1] & 0x80)
            length = hdr[1] & 0x7F
            frame_timeout = max(self._connect_timeout, rem or 0.0)

            if length == 126:
                ext = self._read_exact(
                    2, timeout_seconds=frame_timeout, allow_timeout_before_first_byte=False
                )
                if ext is None:
                    raise _WebSocketClosedError("Truncated 16-bit WebSocket frame length")
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = self._read_exact(
                    8, timeout_seconds=frame_timeout, allow_timeout_before_first_byte=False
                )
                if ext is None:
                    raise _WebSocketClosedError("Truncated 64-bit WebSocket frame length")
                length = struct.unpack("!Q", ext)[0]

            mask_key = b""
            if masked:
                mk = self._read_exact(
                    4, timeout_seconds=frame_timeout, allow_timeout_before_first_byte=False
                )
                if mk is None:
                    raise _WebSocketClosedError("Truncated WebSocket frame mask key")
                mask_key = mk

            payload = self._read_exact(
                length, timeout_seconds=frame_timeout, allow_timeout_before_first_byte=False
            )
            if payload is None:
                raise _WebSocketClosedError("Truncated WebSocket frame payload")
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == _WS_OP_PING:
                with contextlib.suppress(OSError):
                    self._send_frame(_WS_OP_PONG, payload[:125])
                continue
            if opcode == _WS_OP_PONG:
                continue
            if opcode == _WS_OP_CLOSE:
                with contextlib.suppress(OSError):
                    self._send_frame(_WS_OP_CLOSE, payload[:2])
                self._drop_socket()
                raise _WebSocketClosedError("WebSocket peer sent CLOSE frame")

            if opcode == _WS_OP_TEXT:
                fragments = [payload]
                assembling_text = not fin
                if fin:
                    return b"".join(fragments).decode("utf-8")
                continue
            if opcode == _WS_OP_CONTINUATION and assembling_text:
                fragments.append(payload)
                if fin:
                    assembling_text = False
                    return b"".join(fragments).decode("utf-8")
                continue
            if opcode == _WS_OP_BINARY:
                continue

    def _drop_socket(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
        self._sock = None
        self._buffer.clear()

    def close(self) -> None:
        """Send a masked CLOSE frame and close the underlying TCP/TLS socket."""
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.settimeout(1.0)
                self._send_frame(_WS_OP_CLOSE, struct.pack("!H", 1000))
        self._drop_socket()


class WebSocketMarketStream:
    """Real pure-Python stdlib RFC 6455 Binance USD-M combined public WebSocket MarketStream."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_WS_BASE_URL,
        connect_timeout_seconds: float = 10.0,
        auto_reconnect: bool = True,
        max_reconnect_attempts: int = 3,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        if not cleaned.startswith(("ws://", "wss://")):
            raise ValueError(
                f"WebSocketMarketStream.base_url must start with ws:// or wss://, got {base_url!r}"
            )
        self._base_url = cleaned
        self._auto_reconnect = bool(auto_reconnect)
        self._max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self._client = _StdlibWebSocketClient(
            connect_timeout_seconds=connect_timeout_seconds,
            ssl_context=ssl_context,
        )
        self._subscribed_symbols: tuple[str, ...] = ()
        self._closed: bool = False

    @property
    def subscribed_symbols(self) -> tuple[str, ...]:
        return self._subscribed_symbols

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def is_exhausted(self) -> bool:
        """Only True once explicitly closed; read timeouts return None without EOF."""
        return self._closed

    def _stream_url(self, symbols: Sequence[str]) -> str:
        streams: list[str] = []
        for sym in symbols:
            low = sym.strip().lower()
            streams.append(f"{low}@kline_1h")
            streams.append(f"{low}@bookTicker")
            streams.append(f"{low}@markPrice@1s")
        return f"{self._base_url}/stream?streams={'/'.join(streams)}"

    def subscribe(self, symbols: Sequence[str]) -> None:
        """Connect to Binance USD-M combined public streams for the requested contracts."""
        cleaned = tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
        if not cleaned:
            raise MarketStreamError("WebSocketMarketStream.subscribe requires at least one symbol")
        self._subscribed_symbols = cleaned
        self._closed = False
        self._client.connect(self._stream_url(cleaned))

    def _reconnect(self) -> None:
        if not self._subscribed_symbols:
            raise MarketStreamError("Cannot reconnect WebSocketMarketStream before subscribe()")
        url = self._stream_url(self._subscribed_symbols)
        last_err: Exception | None = None
        for _ in range(self._max_reconnect_attempts):
            try:
                self._client.connect(url)
                return
            except MarketStreamError as exc:
                last_err = exc
        raise MarketStreamError(
            f"WebSocketMarketStream failed to reconnect after {self._max_reconnect_attempts} "
            f"attempt(s): {last_err}"
        )

    def next_event(self, *, timeout_seconds: float | None = None) -> MarketStreamEvent | None:
        """Receive and decode the next typed public market event, or None on timeout/close."""
        if self._closed:
            return None
        if not self._client.connected:
            if self._subscribed_symbols and self._auto_reconnect:
                self._reconnect()
            else:
                return None

        deadline = (
            (time.monotonic() + max(0.0, timeout_seconds)) if timeout_seconds is not None else None
        )
        while True:
            rem: float | None = None
            if deadline is not None:
                rem = max(0.0, deadline - time.monotonic())
            try:
                raw_text = self._client.recv_text(timeout_seconds=rem)
            except _WebSocketClosedError:
                if self._auto_reconnect and self._max_reconnect_attempts > 0:
                    self._reconnect()
                    continue
                self._closed = True
                return None

            if raw_text is None:
                return None
            parsed = parse_binance_stream_message(raw_text)
            if parsed is not None:
                return parsed
            if deadline is not None and time.monotonic() >= deadline:
                return None

    def close(self) -> None:
        """Send WebSocket CLOSE and tear down the TCP/TLS connection cleanly."""
        self._closed = True
        self._client.close()


class WebSocketUserDataStream:
    """Real pure-Python stdlib RFC 6455 Binance USD-M private User Data Stream client."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_WS_BASE_URL,
        connect_timeout_seconds: float = 10.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        if not cleaned.startswith(("ws://", "wss://")):
            raise ValueError(
                "WebSocketUserDataStream.base_url must start with ws:// or wss://, "
                f"got {base_url!r}"
            )
        self._base_url = cleaned
        self._client = _StdlibWebSocketClient(
            connect_timeout_seconds=connect_timeout_seconds,
            ssl_context=ssl_context,
        )
        self._listen_key: str | None = None
        self._closed: bool = False

    @property
    def listen_key(self) -> str | None:
        return self._listen_key

    @property
    def closed(self) -> bool:
        return self._closed

    def connect(self, listen_key: str) -> None:
        """Connect to `<base_url>/ws/<listen_key>` using RFC 6455 WebSocket Upgrade."""
        cleaned = listen_key.strip()
        if not cleaned:
            raise MarketStreamError("UserDataStream listen_key must be non-empty")
        self._listen_key = cleaned
        self._closed = False
        self._client.connect(f"{self._base_url}/ws/{cleaned}")

    def next_event(self, *, timeout_seconds: float | None = None) -> UserDataStreamEvent | None:
        """Receive and decode the next private User Data Stream event, or None on timeout."""
        if self._closed or not self._client.connected:
            return None
        deadline = (
            (time.monotonic() + max(0.0, timeout_seconds)) if timeout_seconds is not None else None
        )
        while True:
            rem: float | None = None
            if deadline is not None:
                rem = max(0.0, deadline - time.monotonic())
            raw_text = self._client.recv_text(timeout_seconds=rem)
            if raw_text is None:
                return None
            parsed = parse_binance_user_stream_message(raw_text)
            if parsed is not None:
                return parsed
            if deadline is not None and time.monotonic() >= deadline:
                return None

    def close(self) -> None:
        """Send WebSocket CLOSE and tear down the private stream socket cleanly."""
        self._closed = True
        self._client.close()
