"""Outer HTTP transport seam and production/in-memory adapters."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType, TracebackType
from typing import Any, Literal, Protocol, Self
from urllib.parse import urlsplit

import httpx

HttpMethod = Literal["GET", "POST", "PUT", "DELETE"]
_ALLOWED_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "DELETE"})


class HttpTransportError(RuntimeError):
    """Raised when an HTTP request fails at the transport or protocol boundary."""


class HttpStatusError(HttpTransportError):
    """Raised when an HTTP response carries an error status code (>= 400)."""

    def __init__(self, *, status_code: int, url: str, body: bytes) -> None:
        self.status_code = status_code
        self.url = url
        self.body = body
        preview = body[:200].decode("utf-8", errors="replace").strip()
        detail = f": {preview}" if preview else ""
        super().__init__(f"HTTP {status_code} for {url}{detail}")


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """Immutable HTTP request crossing the outer network seam."""

    method: HttpMethod
    url: str
    params: Mapping[str, str] = field(default_factory=dict)
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes | None = None
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.method not in _ALLOWED_METHODS:
            raise ValueError(f"Unsupported HTTP method: {self.method!r}")
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use http:// or https:// with a non-empty host")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Immutable HTTP response returned from the outer network seam."""

    status_code: int
    headers: Mapping[str, str]
    body: bytes
    url: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))

    def header(self, name: str) -> str | None:
        """Look up a response header case-insensitively."""
        target = name.lower()
        for key, value in self.headers.items():
            if key.lower() == target:
                return value
        return None

    def text(self, encoding: str = "utf-8") -> str:
        """Decode the raw response bytes into text."""
        return self.body.decode(encoding)

    def json(self) -> Any:
        """Decode the response body as UTF-8 JSON."""
        return json.loads(self.text())

    def raise_for_status(self) -> None:
        """Raise HttpStatusError when the response status is 4xx or 5xx."""
        if self.status_code >= 400:
            raise HttpStatusError(status_code=self.status_code, url=self.url, body=self.body)


class HttpTransport(Protocol):
    """Outer seam for executing outbound HTTP requests."""

    def send(self, request: HttpRequest) -> HttpResponse:
        """Execute an HTTP request and return its response."""
        ...


class HttpxTransport:
    """Production HTTP transport adapter backed by httpx.Client."""

    def __init__(self, *, trust_env: bool = True) -> None:
        self._client = httpx.Client(follow_redirects=True, trust_env=trust_env)

    def send(self, request: HttpRequest) -> HttpResponse:
        try:
            response = self._client.request(
                method=request.method,
                url=request.url,
                params=dict(request.params) if request.params else None,
                headers=dict(request.headers) if request.headers else None,
                content=request.body,
                timeout=request.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise HttpTransportError(f"HTTP request failed for {request.url}: {exc}") from exc

        return HttpResponse(
            status_code=response.status_code,
            headers=dict(response.headers.items()),
            body=response.content,
            url=str(response.url),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class InMemoryHttpTransport:
    """Deterministic HTTP transport adapter for in-memory fixtures and fakes."""

    def __init__(self, handler: Callable[[HttpRequest], HttpResponse]) -> None:
        self._handler = handler
        self._recorded: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self._recorded.append(request)
        return self._handler(request)

    @property
    def recorded_requests(self) -> tuple[HttpRequest, ...]:
        return tuple(self._recorded)
