"""Behavior tests for real pure-stdlib RFC 6455 WebSocket outer stream seams over 127.0.0.1."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import socket
import struct
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.runtime import (
    BookTickerEvent,
    ClosedKlineEvent,
    HttpRequest,
    HttpResponse,
    InMemoryHttpTransport,
    ManualClock,
    MarketStream,
    MarkPriceEvent,
    UserAccountUpdateEvent,
    UserDataStream,
    UserListenKeyExpiredEvent,
    UserOrderUpdateEvent,
    WebSocketMarketStream,
    WebSocketUserDataStream,
)

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
HOUR_MS = 3_600_000


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def _send_server_frame(
    conn: socket.socket, opcode: int, payload: bytes, *, fin: bool = True
) -> None:
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", b0, length)
    elif length < 65_536:
        header = struct.pack("!BBH", b0, 126, length)
    else:
        header = struct.pack("!BBQ", b0, 127, length)
    conn.sendall(header + payload)


def _read_client_frame(conn: socket.socket) -> tuple[int, bytes, bool]:
    hdr = _recv_exact(conn, 2)
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(conn, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(conn, 8))[0]
    mask_key = _recv_exact(conn, 4) if masked else b""
    raw = _recv_exact(conn, length)
    unmasked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(raw)) if masked else raw
    return opcode, unmasked, masked


class _LoopbackWebSocketServer:
    """Minimal pure-stdlib RFC 6455 loopback TCP server for seam-level WebSocket verification."""

    def __init__(self, handler: Callable[[socket.socket, str, int], None]) -> None:
        self._handler = handler
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port: int = int(self._sock.getsockname()[1])
        self.paths: list[str] = []
        self._stop = threading.Event()
        self._conn_count = 0
        self._thread = threading.Thread(target=self._serve, daemon=True)

    @property
    def base_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=2.0)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn_idx = self._conn_count
            self._conn_count += 1
            t = threading.Thread(target=self._handle_conn, args=(conn, conn_idx), daemon=True)
            t.start()

    def _handle_conn(self, conn: socket.socket, conn_idx: int) -> None:
        conn.settimeout(2.0)
        try:
            raw_req = b""
            while b"\r\n\r\n" not in raw_req:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                raw_req += chunk
            head_text = raw_req.split(b"\r\n\r\n", 1)[0].decode("utf-8")
            lines = head_text.split("\r\n")
            req_path = lines[0].split(" ")[1]
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            ws_key = headers["sec-websocket-key"]
            accept = base64.b64encode(
                hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            response = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
            conn.sendall(response)
            self.paths.append(req_path)
            self._handler(conn, req_path, conn_idx)
        except Exception:
            return
        finally:
            with contextlib.suppress(OSError):
                conn.close()


def test_websocket_market_stream_real_loopback_frames_ping_pong_timeout_and_reconnect() -> None:
    pongs_received: list[tuple[bytes, bool]] = []
    close_received: list[bool] = []

    bbo_json = json.dumps(
        {
            "stream": "btcusdt@bookTicker",
            "data": {
                "e": "bookTicker",
                "E": HOUR_MS + 100,
                "s": "BTCUSDT",
                "b": "50000.0",
                "B": "2.0",
                "a": "50001.0",
                "A": "3.0",
            },
        }
    ).encode("utf-8")

    # Fragmented markPriceUpdate message split across 2 frames (FIN=0 text + FIN=1 continuation)
    mark_json = json.dumps(
        {
            "stream": "btcusdt@markPrice@1s",
            "data": {
                "e": "markPriceUpdate",
                "E": HOUR_MS + 200,
                "s": "BTCUSDT",
                "p": "50000.5",
                "i": "50000.2",
                "r": "0.0001",
                "T": 8 * HOUR_MS,
            },
        }
    ).encode("utf-8")

    unclosed_kline_json = json.dumps(
        {
            "stream": "btcusdt@kline_1h",
            "data": {
                "e": "kline",
                "E": HOUR_MS - 500,
                "s": "BTCUSDT",
                "k": {
                    "t": 0,
                    "T": HOUR_MS - 1,
                    "s": "BTCUSDT",
                    "o": "49900",
                    "h": "50100",
                    "l": "49800",
                    "c": "50000",
                    "v": "10",
                    "q": "500000",
                    "n": 100,
                    "V": "5",
                    "Q": "250000",
                    "x": False,
                },
            },
        }
    ).encode("utf-8")

    closed_kline_json = json.dumps(
        {
            "stream": "btcusdt@kline_1h",
            "data": {
                "e": "kline",
                "E": HOUR_MS + 300,
                "s": "BTCUSDT",
                "k": {
                    "t": 0,
                    "T": HOUR_MS - 1,
                    "s": "BTCUSDT",
                    "o": "49900",
                    "h": "50100",
                    "l": "49800",
                    "c": "50005",
                    "v": "12",
                    "q": "600000",
                    "n": 120,
                    "V": "6",
                    "Q": "300000",
                    "x": True,
                },
            },
        }
    ).encode("utf-8")

    def _server_handler(conn: socket.socket, _path: str, conn_idx: int) -> None:
        if conn_idx == 0:
            # 1. Send unclosed kline (must be skipped) + PING (must receive masked PONG) + BBO
            _send_server_frame(conn, 0x1, unclosed_kline_json, fin=True)
            _send_server_frame(conn, 0x9, b"hb-42", fin=True)
            op, payload, masked = _read_client_frame(conn)
            if op == 0xA:
                pongs_received.append((payload, masked))
            _send_server_frame(conn, 0x1, bbo_json, fin=True)
            # 2. Send fragmented markPriceUpdate across 2 frames
            split_idx = len(mark_json) // 2
            _send_server_frame(conn, 0x1, mark_json[:split_idx], fin=False)
            _send_server_frame(conn, 0x0, mark_json[split_idx:], fin=True)
            # 3. Pause to trigger read timeout, then drop connection abruptly to test reconnect.
            time.sleep(0.18)
            return
        # Reconnected session (conn_idx == 1): send closed kline and wait for client CLOSE
        _send_server_frame(conn, 0x1, closed_kline_json, fin=True)
        try:
            op, _payload, masked = _read_client_frame(conn)
            if op == 0x8 and masked:
                close_received.append(True)
        except Exception:
            pass

    server = _LoopbackWebSocketServer(_server_handler)
    server.start()
    try:
        stream = WebSocketMarketStream(base_url=server.base_url, auto_reconnect=True)
        assert isinstance(stream, MarketStream)
        stream.subscribe(["BTCUSDT"])

        ev1 = stream.next_event(timeout_seconds=1.0)
        assert isinstance(ev1, BookTickerEvent)
        assert ev1.symbol == "BTCUSDT"
        assert ev1.bid_price == 50_000.0
        assert ev1.ask_price == 50_001.0

        ev2 = stream.next_event(timeout_seconds=1.0)
        assert isinstance(ev2, MarkPriceEvent)
        assert ev2.symbol == "BTCUSDT"
        assert ev2.mark_price == 50_000.5

        # Read timeout returns None while stream remains NOT exhausted!
        ev_timeout = stream.next_event(timeout_seconds=0.05)
        assert ev_timeout is None
        exhausted_before_close = stream.is_exhausted
        assert exhausted_before_close is False

        # Server drops conn 0 -> client transparently reconnects and decodes closed kline.
        ev3 = stream.next_event(timeout_seconds=1.0)
        assert isinstance(ev3, ClosedKlineEvent)
        assert ev3.symbol == "BTCUSDT"
        assert ev3.close == 50_005.0
        assert ev3.decision_bar_ms == HOUR_MS

        stream.close()
        exhausted_after_close = stream.is_exhausted
        assert exhausted_after_close is True
        time.sleep(0.05)
    finally:
        server.stop()

    assert len(server.paths) == 2
    assert "btcusdt@kline_1h" in server.paths[0]
    assert "btcusdt@bookTicker" in server.paths[0]
    assert "btcusdt@markPrice@1s" in server.paths[0]
    assert pongs_received == [(b"hb-42", True)]
    assert close_received == [True]


def test_websocket_user_data_stream_real_loopback_decodes_private_events_and_timeout() -> None:
    events_payloads: list[dict[str, Any]] = [
        {
            "e": "ORDER_TRADE_UPDATE",
            "E": HOUR_MS + 10,
            "o": {
                "s": "ETHUSDT",
                "c": "agpt_open_ws1",
                "i": 2002,
                "S": "SELL",
                "X": "FILLED",
                "o": "MARKET",
                "R": False,
                "z": "1.5",
                "ap": "2500.0",
                "n": "1.875",
                "rp": "0.0",
            },
        },
        {
            "e": "ACCOUNT_UPDATE",
            "E": HOUR_MS + 20,
            "a": {
                "B": [{"a": "USDT", "wb": "9998.125"}],
                "P": [{"s": "ETHUSDT", "pa": "-1.5", "ep": "2500.0"}],
            },
        },
        {"e": "listenKeyExpired", "E": HOUR_MS + 30},
    ]

    def _server_handler(conn: socket.socket, _path: str, _conn_idx: int) -> None:
        for msg in events_payloads:
            _send_server_frame(conn, 0x1, json.dumps(msg).encode("utf-8"), fin=True)
        time.sleep(0.25)

    server = _LoopbackWebSocketServer(_server_handler)
    server.start()
    try:
        user_stream = WebSocketUserDataStream(base_url=server.base_url)
        assert isinstance(user_stream, UserDataStream)
        user_stream.connect("lk_loopback_secret_1")

        e1 = user_stream.next_event(timeout_seconds=1.0)
        assert isinstance(e1, UserOrderUpdateEvent)
        assert e1.symbol == "ETHUSDT"
        assert e1.executed_qty == 1.5

        e2 = user_stream.next_event(timeout_seconds=1.0)
        assert isinstance(e2, UserAccountUpdateEvent)
        assert e2.wallet_balances["USDT"] == 9998.125

        e3 = user_stream.next_event(timeout_seconds=1.0)
        assert isinstance(e3, UserListenKeyExpiredEvent)
        assert e3.event_time_ms == HOUR_MS + 30

        assert user_stream.next_event(timeout_seconds=0.05) is None
        user_stream.close()
    finally:
        server.stop()

    assert server.paths == ["/ws/lk_loopback_secret_1"]


def test_cli_trade_dry_run_wires_real_websocket_market_stream_via_stream_mode_ws(
    tmp_path: Path,
) -> None:
    """`trade --mode dry-run --stream-mode ws --ws-base-url` streams live WS frames end-to-end."""
    symbols = ("BTCUSDT", "ETHUSDT")
    bar_ms = 30 * HOUR_MS
    clock = ManualClock(datetime.fromtimestamp((bar_ms + 2_000) / 1000.0, tz=UTC))

    def _http_handler(req: HttpRequest) -> HttpResponse:
        body: Any
        if req.url.endswith("/fapi/v1/fundingInfo"):
            body = [{"symbol": s, "fundingIntervalHours": 8} for s in symbols]
        elif req.url.endswith("/fapi/v1/exchangeInfo"):
            body = {
                "symbols": [
                    {
                        "symbol": s,
                        "pair": s,
                        "contractType": "PERPETUAL",
                        "status": "TRADING",
                        "baseAsset": s.removesuffix("USDT"),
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
                    for s in symbols
                ]
            }
        elif req.url.endswith("/fapi/v1/leverageBracket"):
            return HttpResponse(status_code=401, headers={}, body=b"[]", url=req.url)
        elif (
            req.url.endswith("/fapi/v1/klines")
            or req.url.endswith("/fapi/v1/markPriceKlines")
            or req.url.endswith("/fapi/v1/indexPriceKlines")
            or req.url.endswith("/fapi/v1/premiumIndexKlines")
        ):
            sym = req.params.get("symbol") or req.params.get("pair") or "BTCUSDT"
            start_t = int(req.params.get("startTime", "0"))
            end_t = int(req.params.get("endTime", str(bar_ms)))
            is_prem = req.url.endswith("/fapi/v1/premiumIndexKlines")
            base = 100.0 if sym == "BTCUSDT" else 50.0
            slope = 0.005 if sym == "BTCUSDT" else -0.005
            rows: list[list[Any]] = []
            cur = (start_t // HOUR_MS) * HOUR_MS
            while cur <= end_t:
                idx = cur // HOUR_MS
                px = 0.0 if is_prem else base * (1.0 + slope * idx)
                rows.append(
                    [
                        cur,
                        repr(px),
                        repr(px * 1.001 if not is_prem else 0.0),
                        repr(px * 0.999 if not is_prem else 0.0),
                        repr(px),
                        "1000.0",
                        cur + HOUR_MS - 1,
                        "100000.0",
                        100,
                        "500.0",
                        "50000.0",
                        "0",
                    ]
                )
                cur += HOUR_MS
            body = rows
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

    def _ws_handler(conn: socket.socket, _path: str, _conn_idx: int) -> None:
        for sym, px in (("BTCUSDT", 115.0), ("ETHUSDT", 42.5)):
            msg = {
                "stream": f"{sym.lower()}@kline_1h",
                "data": {
                    "e": "kline",
                    "E": bar_ms + 1_000,
                    "s": sym,
                    "k": {
                        "t": bar_ms - HOUR_MS,
                        "T": bar_ms - 1,
                        "s": sym,
                        "o": str(px),
                        "h": str(px * 1.001),
                        "l": str(px * 0.999),
                        "c": str(px),
                        "v": "1000.0",
                        "q": str(1000.0 * px),
                        "n": 100,
                        "V": "500.0",
                        "Q": str(500.0 * px),
                        "x": True,
                    },
                },
            }
            _send_server_frame(conn, 0x1, json.dumps(msg).encode("utf-8"), fin=True)
        time.sleep(0.2)

    server = _LoopbackWebSocketServer(_ws_handler)
    server.start()
    try:
        out = io.StringIO()
        err = io.StringIO()
        rc = run_cli(
            [
                "trade",
                "--mode",
                "dry-run",
                "--seed-factors",
                "momentum_24h",
                "--symbols",
                "BTCUSDT,ETHUSDT",
                "--ledger",
                str(tmp_path / "ws_cli.sqlite"),
                "--stream-mode",
                "ws",
                "--ws-base-url",
                server.base_url,
                "--warmup-bars",
                "28",
                "--cadence-hours",
                "1",
                "--max-bars",
                "1",
                "--json",
            ],
            context=RuntimeContext(clock=clock, http=InMemoryHttpTransport(_http_handler)),
            stdout=out,
            stderr=err,
        )
    finally:
        server.stop()

    assert rc == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["processed_bars"] == 1
    assert payload["reconciliation"]["in_sync"] is True
    assert len(server.paths) == 1
    assert "btcusdt@kline_1h" in server.paths[0]
    assert "ethusdt@kline_1h" in server.paths[0]
