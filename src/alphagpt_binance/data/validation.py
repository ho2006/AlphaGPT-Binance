"""Strictly causal 5m-to-1h aggregation and market data integrity validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphagpt_binance.data.models import DAY_MS, HOUR_MS, DataValidationError
from alphagpt_binance.data.sources import RawFundingRow, RawKlineRow, RawMetricRow

FUNDING_SNAP_TOLERANCE_MS: int = 60_000
_VALID_FUNDING_INTERVALS: frozenset[int] = frozenset({1, 2, 4, 8})


@dataclass(frozen=True, slots=True)
class AggregatedMetrics1h:
    """Strictly causal 1-hour aligned derivative metrics arrays."""

    open_interest: list[float]
    open_interest_value: list[float]
    top_trader_account_ls_ratio: list[float]
    top_trader_position_ls_ratio: list[float]
    global_account_ls_ratio: list[float]
    taker_buy_sell_vol_ratio: list[float]
    metrics_sample_count: list[int]


def check_strictly_increasing_ms(
    times_ms: Sequence[int],
    *,
    label: str,
    unit: str,
) -> None:
    """Reject duplicate or backward epoch-millisecond values in a sequence."""
    prev: int | None = None
    for current in times_ms:
        if prev is not None:
            if current == prev:
                raise DataValidationError(f"{label}: duplicate {unit} {current}")
            if current < prev:
                raise DataValidationError(f"{label}: backward {unit} {current} after {prev}")
        prev = current


def _validate_kline_stream(
    rows: Sequence[RawKlineRow],
    *,
    symbol: str,
    stream_name: str,
    now_ms: int,
    require_positive_prices: bool,
    validate_volume: bool,
) -> list[RawKlineRow]:
    if not rows:
        raise DataValidationError(f"{symbol} {stream_name}: empty kline sequence")

    validated: list[RawKlineRow] = []
    prev_open_ms: int | None = None

    for row in rows:
        if row.open_time_ms % HOUR_MS != 0:
            raise DataValidationError(
                f"{symbol} {stream_name}: bar open time {row.open_time_ms} "
                "is not aligned to a 1-hour UTC boundary"
            )
        expected_close_ms = row.open_time_ms + HOUR_MS - 1
        if row.close_time_ms != expected_close_ms:
            raise DataValidationError(
                f"{symbol} {stream_name}: invalid bar close time {row.close_time_ms} "
                f"for open time {row.open_time_ms} (expected {expected_close_ms})"
            )

        decision_bar_ms = row.open_time_ms + HOUR_MS
        if decision_bar_ms > now_ms or row.close_time_ms >= now_ms:
            raise DataValidationError(
                f"{symbol} {stream_name}: unclosed bar with Decision Bar {decision_bar_ms} "
                f"exceeds clock {now_ms}"
            )

        if prev_open_ms is not None:
            if row.open_time_ms == prev_open_ms:
                raise DataValidationError(
                    f"{symbol} {stream_name}: duplicate bar open time {row.open_time_ms}"
                )
            if row.open_time_ms < prev_open_ms:
                raise DataValidationError(
                    f"{symbol} {stream_name}: backward bar open time "
                    f"{row.open_time_ms} after {prev_open_ms}"
                )
            if row.open_time_ms - prev_open_ms != HOUR_MS:
                raise DataValidationError(
                    f"{symbol} {stream_name}: gap between bar open times "
                    f"{prev_open_ms} and {row.open_time_ms}"
                )

        prices = (row.open, row.high, row.low, row.close)
        if not all(math.isfinite(p) for p in prices):
            raise DataValidationError(
                f"{symbol} {stream_name}: non-finite OHLC price at bar {row.open_time_ms}"
            )
        if require_positive_prices and any(p <= 0.0 for p in prices):
            raise DataValidationError(
                f"{symbol} {stream_name}: non-positive OHLC price at bar {row.open_time_ms}"
            )
        if (
            row.low > row.high
            or row.open < row.low
            or row.open > row.high
            or row.close < row.low
            or row.close > row.high
        ):
            raise DataValidationError(
                f"{symbol} {stream_name}: inconsistent OHLC bounds at bar {row.open_time_ms}"
            )

        if validate_volume:
            vols = (row.volume, row.quote_volume, row.taker_buy_volume, row.taker_buy_quote_volume)
            if not all(math.isfinite(v) and v >= 0.0 for v in vols) or row.trade_count < 0:
                raise DataValidationError(
                    f"{symbol} {stream_name}: negative or non-finite volume/count "
                    f"at bar {row.open_time_ms}"
                )
            if row.taker_buy_volume > row.volume + 1e-8:
                raise DataValidationError(
                    f"{symbol} {stream_name}: taker_buy_volume exceeds volume "
                    f"at bar {row.open_time_ms}"
                )
            if row.taker_buy_quote_volume > row.quote_volume + 1e-5:
                raise DataValidationError(
                    f"{symbol} {stream_name}: taker_buy_quote_volume exceeds quote_volume "
                    f"at bar {row.open_time_ms}"
                )

        validated.append(row)
        prev_open_ms = row.open_time_ms

    return validated


def validate_raw_metrics_5m(
    rows: Sequence[RawMetricRow],
    *,
    symbol: str,
    now_ms: int,
) -> list[RawMetricRow]:
    """Validate raw 5-minute derivative metrics ordering, non-negativity, and closed boundary."""
    check_strictly_increasing_ms(
        [row.metric_time_ms for row in rows],
        label=f"{symbol} metrics",
        unit="metric observation time",
    )
    validated: list[RawMetricRow] = []
    for row in rows:
        if row.metric_time_ms > now_ms:
            raise DataValidationError(
                f"{symbol} metrics: future metric observation time {row.metric_time_ms} "
                f"exceeds clock {now_ms}"
            )
        for val in (
            row.open_interest,
            row.open_interest_value,
            row.top_trader_account_ls_ratio,
            row.top_trader_position_ls_ratio,
            row.global_account_ls_ratio,
            row.taker_buy_sell_vol_ratio,
        ):
            if math.isinf(val) or (not math.isnan(val) and val < 0.0):
                raise DataValidationError(
                    f"{symbol} metrics: illegal derivative metric value {val!r} "
                    f"at {row.metric_time_ms}"
                )
        validated.append(row)

    return validated


def aggregate_metrics_5m_to_1h(
    open_times_ms: Sequence[int],
    metrics_rows: Sequence[RawMetricRow],
) -> AggregatedMetrics1h:
    """Causally aggregate 5m metrics onto each 1h bar over `(open_time_ms, open_time_ms + 1h]`.

    Stock/ratio metrics take the last non-NaN observation in the half-open interval;
    taker buy/sell volume ratio takes the mean of non-NaN observations. Missing values
    remain explicit NaN and are never zero-filled.
    """
    n_bars = len(open_times_ms)
    oi_out: list[float] = [math.nan] * n_bars
    oi_val_out: list[float] = [math.nan] * n_bars
    top_acc_out: list[float] = [math.nan] * n_bars
    top_pos_out: list[float] = [math.nan] * n_bars
    global_acc_out: list[float] = [math.nan] * n_bars
    taker_ratio_out: list[float] = [math.nan] * n_bars
    counts_out: list[int] = [0] * n_bars

    if not metrics_rows or n_bars == 0:
        return AggregatedMetrics1h(
            open_interest=oi_out,
            open_interest_value=oi_val_out,
            top_trader_account_ls_ratio=top_acc_out,
            top_trader_position_ls_ratio=top_pos_out,
            global_account_ls_ratio=global_acc_out,
            taker_buy_sell_vol_ratio=taker_ratio_out,
            metrics_sample_count=counts_out,
        )

    m_idx = 0
    m_len = len(metrics_rows)

    for b_idx, open_ms in enumerate(open_times_ms):
        decision_bar_ms = open_ms + HOUR_MS

        while m_idx < m_len and metrics_rows[m_idx].metric_time_ms <= open_ms:
            m_idx += 1

        last_oi = math.nan
        last_oi_val = math.nan
        last_top_acc = math.nan
        last_top_pos = math.nan
        last_global_acc = math.nan
        taker_sum = 0.0
        taker_count = 0
        sample_count = 0

        cursor = m_idx
        while cursor < m_len and metrics_rows[cursor].metric_time_ms <= decision_bar_ms:
            obs = metrics_rows[cursor]
            sample_count += 1
            if not math.isnan(obs.open_interest):
                last_oi = obs.open_interest
            if not math.isnan(obs.open_interest_value):
                last_oi_val = obs.open_interest_value
            if not math.isnan(obs.top_trader_account_ls_ratio):
                last_top_acc = obs.top_trader_account_ls_ratio
            if not math.isnan(obs.top_trader_position_ls_ratio):
                last_top_pos = obs.top_trader_position_ls_ratio
            if not math.isnan(obs.global_account_ls_ratio):
                last_global_acc = obs.global_account_ls_ratio
            if not math.isnan(obs.taker_buy_sell_vol_ratio):
                taker_sum += obs.taker_buy_sell_vol_ratio
                taker_count += 1
            cursor += 1

        m_idx = cursor
        oi_out[b_idx] = last_oi
        oi_val_out[b_idx] = last_oi_val
        top_acc_out[b_idx] = last_top_acc
        top_pos_out[b_idx] = last_top_pos
        global_acc_out[b_idx] = last_global_acc
        taker_ratio_out[b_idx] = taker_sum / taker_count if taker_count > 0 else math.nan
        counts_out[b_idx] = sample_count

    return AggregatedMetrics1h(
        open_interest=oi_out,
        open_interest_value=oi_val_out,
        top_trader_account_ls_ratio=top_acc_out,
        top_trader_position_ls_ratio=top_pos_out,
        global_account_ls_ratio=global_acc_out,
        taker_buy_sell_vol_ratio=taker_ratio_out,
        metrics_sample_count=counts_out,
    )


def build_validated_bars_1h_frame(
    *,
    symbol: str,
    klines: Sequence[RawKlineRow],
    mark_klines: Sequence[RawKlineRow],
    index_klines: Sequence[RawKlineRow],
    premium_klines: Sequence[RawKlineRow],
    metrics_5m: Sequence[RawMetricRow],
    now_ms: int,
) -> pd.DataFrame:
    """Validate all 4 1h kline streams and causally join 5m derivative metrics."""
    valid_klines = _validate_kline_stream(
        klines,
        symbol=symbol,
        stream_name="klines",
        now_ms=now_ms,
        require_positive_prices=True,
        validate_volume=True,
    )
    valid_mark = _validate_kline_stream(
        mark_klines,
        symbol=symbol,
        stream_name="markPriceKlines",
        now_ms=now_ms,
        require_positive_prices=True,
        validate_volume=False,
    )
    valid_index = _validate_kline_stream(
        index_klines,
        symbol=symbol,
        stream_name="indexPriceKlines",
        now_ms=now_ms,
        require_positive_prices=True,
        validate_volume=False,
    )
    valid_premium = _validate_kline_stream(
        premium_klines,
        symbol=symbol,
        stream_name="premiumIndexKlines",
        now_ms=now_ms,
        require_positive_prices=False,
        validate_volume=False,
    )

    kline_opens = [row.open_time_ms for row in valid_klines]
    for name, other in (
        ("markPriceKlines", valid_mark),
        ("indexPriceKlines", valid_index),
        ("premiumIndexKlines", valid_premium),
    ):
        other_opens = [row.open_time_ms for row in other]
        if other_opens != kline_opens:
            raise DataValidationError(
                f"{symbol}: {name} bar open times do not match contract klines "
                f"({len(other_opens)} vs {len(kline_opens)})"
            )

    valid_metrics = validate_raw_metrics_5m(metrics_5m, symbol=symbol, now_ms=now_ms)
    agg = aggregate_metrics_5m_to_1h(kline_opens, valid_metrics)

    return pd.DataFrame(
        {
            "symbol": [symbol] * len(valid_klines),
            "open_time_ms": np.array(kline_opens, dtype=np.int64),
            "close_time_ms": np.array([r.close_time_ms for r in valid_klines], dtype=np.int64),
            "decision_bar_ms": np.array(
                [r.open_time_ms + HOUR_MS for r in valid_klines], dtype=np.int64
            ),
            "open": np.array([r.open for r in valid_klines], dtype=np.float64),
            "high": np.array([r.high for r in valid_klines], dtype=np.float64),
            "low": np.array([r.low for r in valid_klines], dtype=np.float64),
            "close": np.array([r.close for r in valid_klines], dtype=np.float64),
            "volume": np.array([r.volume for r in valid_klines], dtype=np.float64),
            "quote_volume": np.array([r.quote_volume for r in valid_klines], dtype=np.float64),
            "trade_count": np.array([r.trade_count for r in valid_klines], dtype=np.int64),
            "taker_buy_volume": np.array(
                [r.taker_buy_volume for r in valid_klines], dtype=np.float64
            ),
            "taker_buy_quote_volume": np.array(
                [r.taker_buy_quote_volume for r in valid_klines], dtype=np.float64
            ),
            "mark_open": np.array([r.open for r in valid_mark], dtype=np.float64),
            "mark_high": np.array([r.high for r in valid_mark], dtype=np.float64),
            "mark_low": np.array([r.low for r in valid_mark], dtype=np.float64),
            "mark_close": np.array([r.close for r in valid_mark], dtype=np.float64),
            "index_open": np.array([r.open for r in valid_index], dtype=np.float64),
            "index_high": np.array([r.high for r in valid_index], dtype=np.float64),
            "index_low": np.array([r.low for r in valid_index], dtype=np.float64),
            "index_close": np.array([r.close for r in valid_index], dtype=np.float64),
            "premium_open": np.array([r.open for r in valid_premium], dtype=np.float64),
            "premium_high": np.array([r.high for r in valid_premium], dtype=np.float64),
            "premium_low": np.array([r.low for r in valid_premium], dtype=np.float64),
            "premium_close": np.array([r.close for r in valid_premium], dtype=np.float64),
            "open_interest": np.array(agg.open_interest, dtype=np.float64),
            "open_interest_value": np.array(agg.open_interest_value, dtype=np.float64),
            "top_trader_account_ls_ratio": np.array(
                agg.top_trader_account_ls_ratio, dtype=np.float64
            ),
            "top_trader_position_ls_ratio": np.array(
                agg.top_trader_position_ls_ratio, dtype=np.float64
            ),
            "global_account_ls_ratio": np.array(agg.global_account_ls_ratio, dtype=np.float64),
            "taker_buy_sell_vol_ratio": np.array(agg.taker_buy_sell_vol_ratio, dtype=np.float64),
            "metrics_sample_count": np.array(agg.metrics_sample_count, dtype=np.int32),
        }
    )


def snap_settlement_hour_ms(raw_ms: int, *, symbol: str) -> int:
    """Snap a Funding Settlement epoch ms within tolerance to its exact UTC hour boundary."""
    nearest = round(raw_ms / HOUR_MS) * HOUR_MS
    if abs(raw_ms - nearest) > FUNDING_SNAP_TOLERANCE_MS:
        raise DataValidationError(
            f"{symbol} fundingRate: settlement time {raw_ms} is not aligned to a UTC hour boundary"
        )
    return nearest


def build_validated_funding_frame(
    *,
    symbol: str,
    rows: Sequence[RawFundingRow],
    first_open_ms: int,
    last_decision_bar_ms: int,
    default_interval_hours: int,
    now_ms: int,
) -> pd.DataFrame:
    """Validate Funding Settlement ordering, values, and complete schedule coverage."""
    if default_interval_hours not in _VALID_FUNDING_INTERVALS:
        raise DataValidationError(
            f"{symbol} fundingRate: unsupported default interval {default_interval_hours}h"
        )

    check_strictly_increasing_ms(
        [row.funding_time_ms for row in rows],
        label=f"{symbol} fundingRate",
        unit="settlement time",
    )

    normalized_times: list[int] = []
    rates: list[float] = []
    intervals: list[int] = []

    prev_snapped_ms: int | None = None
    prev_interval_h: int | None = None

    for row in rows:
        snapped_ms = snap_settlement_hour_ms(row.funding_time_ms, symbol=symbol)
        if snapped_ms > now_ms:
            raise DataValidationError(
                f"{symbol} fundingRate: future settlement time {snapped_ms} exceeds clock {now_ms}"
            )
        if prev_snapped_ms is not None:
            if snapped_ms == prev_snapped_ms:
                raise DataValidationError(
                    f"{symbol} fundingRate: duplicate UTC settlement hour {snapped_ms}"
                )
            if snapped_ms < prev_snapped_ms:
                raise DataValidationError(
                    f"{symbol} fundingRate: backward UTC settlement hour {snapped_ms}"
                )

        if not math.isfinite(row.funding_rate) or abs(row.funding_rate) >= 1.0:
            raise DataValidationError(
                f"{symbol} fundingRate: invalid funding rate {row.funding_rate!r} at {snapped_ms}"
            )

        if row.funding_interval_hours is not None:
            interval_h = row.funding_interval_hours
            if interval_h not in _VALID_FUNDING_INTERVALS:
                raise DataValidationError(
                    f"{symbol} fundingRate: unsupported interval {interval_h}h at {snapped_ms}"
                )
            if prev_snapped_ms is not None:
                expected_gap_ms = interval_h * HOUR_MS
                actual_gap_ms = snapped_ms - prev_snapped_ms
                if actual_gap_ms != expected_gap_ms:
                    raise DataValidationError(
                        f"{symbol} fundingRate: Funding Settlement coverage gap between "
                        f"{prev_snapped_ms} and {snapped_ms} (expected {expected_gap_ms}ms, "
                        f"got {actual_gap_ms}ms)"
                    )
        else:
            # REST omits per-row fundingIntervalHours: permit known schedule transitions
            # from the prior observed interval to the current fundingInfo interval, while
            # rejecting any gap inconsistent with both.
            if prev_snapped_ms is not None:
                actual_gap_ms = snapped_ms - prev_snapped_ms
                allowed_intervals = (
                    {prev_interval_h, default_interval_hours}
                    if prev_interval_h is not None
                    else {default_interval_hours}
                )
                if actual_gap_ms % HOUR_MS != 0:
                    raise DataValidationError(
                        f"{symbol} fundingRate: non-hourly settlement gap {actual_gap_ms}ms "
                        f"at {snapped_ms}"
                    )
                gap_hours = actual_gap_ms // HOUR_MS
                if gap_hours not in allowed_intervals:
                    expected_gap_ms = default_interval_hours * HOUR_MS
                    raise DataValidationError(
                        f"{symbol} fundingRate: Funding Settlement coverage gap between "
                        f"{prev_snapped_ms} and {snapped_ms} (expected {expected_gap_ms}ms, "
                        f"got {actual_gap_ms}ms)"
                    )
                interval_h = gap_hours
            else:
                interval_h = default_interval_hours

        normalized_times.append(snapped_ms)
        rates.append(row.funding_rate)
        intervals.append(interval_h)
        prev_snapped_ms = snapped_ms
        prev_interval_h = interval_h

    # Verify leading and trailing Funding Settlement coverage.
    # For UTC midnight end boundaries (end of day/month archives), require coverage across
    # `[first_open_ms, last_decision_bar_ms)`; for mid-day Decision Bars (e.g. 08:00 or 16:00),
    # also require any settlement due at exact `last_decision_bar_ms`.
    require_exact_end_boundary = last_decision_bar_ms % DAY_MS != 0

    leading_interval_h = intervals[0] if intervals else default_interval_hours
    leading_interval_ms = leading_interval_h * HOUR_MS
    first_expected_ms = (
        (first_open_ms + leading_interval_ms - 1) // leading_interval_ms
    ) * leading_interval_ms

    needs_coverage = (
        first_expected_ms <= last_decision_bar_ms
        if require_exact_end_boundary
        else first_expected_ms < last_decision_bar_ms
    )

    if needs_coverage:
        if not normalized_times:
            raise DataValidationError(
                f"{symbol} fundingRate: missing Funding Settlement coverage starting at "
                f"{first_expected_ms}"
            )
        if normalized_times[0] > first_expected_ms:
            raise DataValidationError(
                f"{symbol} fundingRate: missing leading Funding Settlement at "
                f"{first_expected_ms} (first observed {normalized_times[0]})"
            )
        trailing_interval_ms = intervals[-1] * HOUR_MS
        next_expected_after_last = normalized_times[-1] + trailing_interval_ms
        missing_trailing = (
            next_expected_after_last <= last_decision_bar_ms
            if require_exact_end_boundary
            else next_expected_after_last < last_decision_bar_ms
        )
        if missing_trailing:
            raise DataValidationError(
                f"{symbol} fundingRate: missing trailing Funding Settlement at "
                f"{next_expected_after_last} before Decision Bar {last_decision_bar_ms}"
            )

    return pd.DataFrame(
        {
            "symbol": [symbol] * len(normalized_times),
            "funding_time_ms": np.array(normalized_times, dtype=np.int64),
            "funding_rate": np.array(rates, dtype=np.float64),
            "funding_interval_hours": np.array(intervals, dtype=np.int32),
        }
    )
