"""Outer UTC clock seam and deterministic test adapter."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Datetime must be timezone-aware")
    return dt.astimezone(UTC)


def to_utc_ms(dt: datetime) -> int:
    """Convert a timezone-aware datetime to integer UTC epoch milliseconds."""
    delta = ensure_utc(dt) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


def format_utc_ms(epoch_ms: int, *, zero_label: str = "none") -> str:
    """Format integer UTC epoch milliseconds as an ISO-8601 UTC string with trailing 'Z'."""
    if epoch_ms <= 0:
        return zero_label
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=UTC).isoformat().replace("+00:00", "Z")


def _validate_duration(seconds: float) -> float:
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError("Duration must be finite and non-negative")
    return float(seconds)


class Clock(Protocol):
    """Outer seam for reading UTC time and suspending execution."""

    def now_utc(self) -> datetime:
        """Return the current timezone-aware UTC datetime."""
        ...

    def now_ms(self) -> int:
        """Return the current UTC timestamp in integer epoch milliseconds."""
        ...

    def sleep(self, seconds: float) -> None:
        """Suspend execution for a finite, non-negative number of seconds."""
        ...


class SystemClock:
    """Production UTC clock backed by the operating system clock."""

    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def now_ms(self) -> int:
        return to_utc_ms(self.now_utc())

    def sleep(self, seconds: float) -> None:
        validated = _validate_duration(seconds)
        if validated > 0.0:
            time.sleep(validated)


class ManualClock:
    """Deterministic UTC clock adapter for tests and replay."""

    def __init__(self, initial_utc: datetime) -> None:
        self._now = ensure_utc(initial_utc)

    def now_utc(self) -> datetime:
        return self._now

    def now_ms(self) -> int:
        return to_utc_ms(self._now)

    def set_time(self, dt: datetime) -> None:
        self._now = ensure_utc(dt)

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=_validate_duration(seconds))

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)
