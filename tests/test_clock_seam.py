"""Behavior tests for the outer UTC Clock seam."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from alphagpt_binance.runtime.clock import Clock, ManualClock, SystemClock, to_utc_ms


def test_manual_clock_normalizes_aware_offset_to_utc_and_exact_epoch_ms() -> None:
    utc_plus_8 = timezone(timedelta(hours=8))
    clock: Clock = ManualClock(datetime(2026, 1, 1, 8, 0, 0, tzinfo=utc_plus_8))

    assert clock.now_utc() == datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    assert clock.now_ms() == 1_767_225_600_000


def test_to_utc_ms_preserves_millisecond_precision() -> None:
    dt = datetime(1970, 1, 1, 0, 0, 1, 250_999, tzinfo=UTC)
    assert to_utc_ms(dt) == 1_250


def test_manual_clock_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        ManualClock(datetime(2026, 1, 1, 0, 0, 0))

    clock = ManualClock(datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="timezone-aware"):
        clock.set_time(datetime(2026, 1, 2, 0, 0, 0))


def test_manual_clock_advance_sleep_and_set_time_progress_deterministically() -> None:
    clock = ManualClock(datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC))

    clock.advance(1.5)
    assert clock.now_ms() == 1_767_225_601_500

    clock.sleep(60.0)
    assert clock.now_utc() == datetime(2026, 1, 1, 0, 1, 1, 500_000, tzinfo=UTC)

    clock.set_time(datetime(2026, 1, 1, 4, 0, 0, tzinfo=UTC))
    assert clock.now_utc() == datetime(2026, 1, 1, 4, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize("bad_seconds", [-0.1, float("nan"), float("inf")])
def test_manual_clock_rejects_invalid_durations(bad_seconds: float) -> None:
    clock = ManualClock(datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC))

    with pytest.raises(ValueError, match="finite and non-negative"):
        clock.advance(bad_seconds)

    with pytest.raises(ValueError, match="finite and non-negative"):
        clock.sleep(bad_seconds)


def test_system_clock_returns_utc_time_and_validates_sleep() -> None:
    clock: Clock = SystemClock()
    before = datetime.now(UTC)
    now = clock.now_utc()
    now_ms = clock.now_ms()
    after = datetime.now(UTC)

    assert now.tzinfo is UTC
    assert before <= now <= after
    assert to_utc_ms(before) <= now_ms <= to_utc_ms(after) + 10

    clock.sleep(0.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        clock.sleep(-1.0)
