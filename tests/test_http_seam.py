"""Behavior tests for the outer HTTP transport seam."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from alphagpt_binance.runtime.http import (
    HttpRequest,
    HttpResponse,
    HttpStatusError,
    HttpTransport,
    HttpTransportError,
    HttpxTransport,
    InMemoryHttpTransport,
)


def test_http_request_validates_url_and_timeout() -> None:
    req = HttpRequest(
        method="GET",
        url="https://fapi.binance.com/fapi/v1/time",
        params={"symbol": "BTCUSDT"},
        headers={"X-MBX-APIKEY": "test-key"},
        timeout_seconds=10.0,
    )
    assert req.method == "GET"
    assert req.url == "https://fapi.binance.com/fapi/v1/time"

    with pytest.raises(ValueError, match="http:// or https://"):
        HttpRequest(method="GET", url="ftp://example.com/archive.zip")

    with pytest.raises(ValueError, match="http:// or https://"):
        HttpRequest(method="GET", url="https://")

    with pytest.raises(ValueError, match="timeout_seconds"):
        HttpRequest(method="GET", url="https://fapi.binance.com/fapi/v1/time", timeout_seconds=0.0)

    with pytest.raises(ValueError, match="timeout_seconds"):
        HttpRequest(
            method="GET",
            url="https://fapi.binance.com/fapi/v1/time",
            timeout_seconds=float("nan"),
        )


def test_http_response_decodes_json_headers_and_raises_on_error_status() -> None:
    ok_response = HttpResponse(
        status_code=200,
        headers={"Content-Type": "application/json", "X-MBX-USED-WEIGHT-1M": "5"},
        body=b'{"symbol":"BTCUSDT","fundingRate":"0.0001"}',
        url="https://fapi.binance.com/fapi/v1/fundingRate",
    )
    ok_response.raise_for_status()
    assert ok_response.header("content-type") == "application/json"
    assert ok_response.header("x-mbx-used-weight-1m") == "5"
    assert ok_response.header("missing") is None
    assert ok_response.text() == '{"symbol":"BTCUSDT","fundingRate":"0.0001"}'
    assert ok_response.json() == {"symbol": "BTCUSDT", "fundingRate": "0.0001"}

    err_response = HttpResponse(
        status_code=429,
        headers={"Retry-After": "10"},
        body=b'{"code":-1003,"msg":"Too many requests"}',
        url="https://fapi.binance.com/fapi/v1/klines",
    )
    with pytest.raises(HttpStatusError) as exc_info:
        err_response.raise_for_status()
    assert exc_info.value.status_code == 429
    assert exc_info.value.url == "https://fapi.binance.com/fapi/v1/klines"


def test_in_memory_http_transport_routes_and_records_requests() -> None:
    def handler(request: HttpRequest) -> HttpResponse:
        if request.url.endswith("/fapi/v1/time"):
            return HttpResponse(
                status_code=200,
                headers={"Content-Type": "application/json"},
                body=b'{"serverTime":1767225600000}',
                url=request.url,
            )
        return HttpResponse(status_code=404, headers={}, body=b"not found", url=request.url)

    transport: HttpTransport = InMemoryHttpTransport(handler)
    req = HttpRequest(method="GET", url="https://fapi.binance.com/fapi/v1/time")
    resp = transport.send(req)

    assert resp.status_code == 200
    assert resp.json() == {"serverTime": 1_767_225_600_000}
    assert isinstance(transport, InMemoryHttpTransport)
    assert transport.recorded_requests == (req,)


def test_httpx_transport_round_trips_against_local_server_and_wraps_network_errors() -> None:
    class _EchoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/rate-limit"):
                encoded = b'{"code":-1003}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            payload: dict[str, Any] = {
                "method": "GET",
                "path": self.path,
                "custom_header": self.headers.get("X-Test-Trace"),
            }
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = {"method": "POST", "path": self.path, "body": raw.decode("utf-8")}
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EchoHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        with HttpxTransport(trust_env=False) as transport:
            get_resp = transport.send(
                HttpRequest(
                    method="GET",
                    url=f"{base_url}/fapi/v1/klines",
                    params={"symbol": "BTCUSDT", "interval": "1h"},
                    headers={"X-Test-Trace": "seam-check"},
                )
            )
            get_resp.raise_for_status()
            assert get_resp.json() == {
                "method": "GET",
                "path": "/fapi/v1/klines?symbol=BTCUSDT&interval=1h",
                "custom_header": "seam-check",
            }

            post_resp = transport.send(
                HttpRequest(
                    method="POST",
                    url=f"{base_url}/webhook",
                    headers={"Content-Type": "application/json"},
                    body=b'{"event":"rebalance"}',
                )
            )
            assert post_resp.status_code == 201
            assert post_resp.json() == {
                "method": "POST",
                "path": "/webhook",
                "body": '{"event":"rebalance"}',
            }

            rl_resp = transport.send(HttpRequest(method="GET", url=f"{base_url}/rate-limit"))
            with pytest.raises(HttpStatusError) as exc_info:
                rl_resp.raise_for_status()
            assert exc_info.value.status_code == 429
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Connecting to the now-closed local port must raise HttpTransportError (not raw httpx error).
    with (
        HttpxTransport(trust_env=False) as transport,
        pytest.raises(HttpTransportError),
    ):
        transport.send(
            HttpRequest(method="GET", url=f"http://127.0.0.1:{port}/closed", timeout_seconds=1.0)
        )
