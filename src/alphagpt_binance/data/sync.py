"""Top-level orchestration for survivorship-bias-free Binance USD-M data sync."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

from alphagpt_binance.data.models import (
    DAY_MS,
    HOUR_MS,
    REST_RETENTION_MS,
    SCHEMA_VERSION,
    ContractSpec,
    DataEndpoints,
    DataSyncConfig,
    DataSyncReport,
    DataValidationError,
    KlineDataset,
    MarginBracket,
    SymbolSyncReport,
)
from alphagpt_binance.data.sources import (
    RawFundingRow,
    RawKlineRow,
    RawMetricRow,
    discover_usdm_perpetual_symbols,
    fetch_exchange_contract_specs,
    fetch_funding_intervals,
    fetch_margin_brackets,
    fetch_rest_funding_rates,
    fetch_rest_klines,
    fetch_rest_metrics_5m,
    fetch_verified_vision_csv,
    parse_funding_csv,
    parse_kline_csv,
    parse_metrics_csv,
)
from alphagpt_binance.data.store import ParquetMarketStore, year_month_from_ms
from alphagpt_binance.data.validation import (
    FUNDING_SNAP_TOLERANCE_MS,
    build_validated_bars_1h_frame,
    build_validated_funding_frame,
    check_strictly_increasing_ms,
    snap_settlement_hour_ms,
    validate_raw_metrics_5m,
)
from alphagpt_binance.runtime.clock import Clock, to_utc_ms
from alphagpt_binance.runtime.http import HttpTransport

_DEFAULT_START_UTC = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class _SymbolFetchContext:
    """Shared transport and clock context for fetching all streams of one contract."""

    http: HttpTransport
    endpoints: DataEndpoints
    symbol: str
    exchange_spec: ContractSpec | None
    now_ms: int


def _floor_hour_ms(epoch_ms: int) -> int:
    return (epoch_ms // HOUR_MS) * HOUR_MS


def _ceil_hour_ms(epoch_ms: int) -> int:
    return ((epoch_ms + HOUR_MS - 1) // HOUR_MS) * HOUR_MS


def _iter_months(start_ms: int, end_ms: int) -> list[tuple[int, int, int, int]]:
    """Yield `(year, month, month_start_ms, month_end_ms)` overlapping `[start_ms, end_ms)`."""
    if start_ms >= end_ms:
        return []
    cur = datetime.fromtimestamp(start_ms / 1000, tz=UTC).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    months: list[tuple[int, int, int, int]] = []
    while True:
        m_start_ms = to_utc_ms(cur)
        if m_start_ms >= end_ms:
            break
        nxt = (
            datetime(cur.year + 1, 1, 1, tzinfo=UTC)
            if cur.month == 12
            else datetime(cur.year, cur.month + 1, 1, tzinfo=UTC)
        )
        m_end_ms = to_utc_ms(nxt)
        months.append((cur.year, cur.month, m_start_ms, m_end_ms))
        cur = nxt
    return months


def _iter_days(start_ms: int, end_ms: int) -> list[tuple[str, int, int]]:
    """Yield `(YYYY-MM-DD, day_start_ms, day_end_ms)` overlapping `[start_ms, end_ms)`."""
    if start_ms >= end_ms:
        return []
    cur = datetime.fromtimestamp(start_ms / 1000, tz=UTC).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    days: list[tuple[str, int, int]] = []
    while True:
        d_start_ms = to_utc_ms(cur)
        if d_start_ms >= end_ms:
            break
        nxt = cur + timedelta(days=1)
        d_end_ms = to_utc_ms(nxt)
        days.append((cur.strftime("%Y-%m-%d"), d_start_ms, d_end_ms))
        cur = nxt
    return days


def _contiguous_hour_gaps(
    start_ms: int,
    end_ms: int,
    covered_open_times: set[int],
) -> list[tuple[int, int]]:
    """Group uncovered 1-hour slots in `[start_ms, end_ms)` into contiguous `[a, b)` ranges."""
    gaps: list[tuple[int, int]] = []
    gap_start: int | None = None
    cursor = start_ms
    while cursor < end_ms:
        if cursor not in covered_open_times:
            if gap_start is None:
                gap_start = cursor
        elif gap_start is not None:
            gaps.append((gap_start, cursor))
            gap_start = None
        cursor += HOUR_MS
    if gap_start is not None:
        gaps.append((gap_start, end_ms))
    return gaps


def _metric_rows_equal(a: RawMetricRow, b: RawMetricRow) -> bool:
    if a.metric_time_ms != b.metric_time_ms:
        return False
    pairs = (
        (a.open_interest, b.open_interest),
        (a.open_interest_value, b.open_interest_value),
        (a.top_trader_account_ls_ratio, b.top_trader_account_ls_ratio),
        (a.top_trader_position_ls_ratio, b.top_trader_position_ls_ratio),
        (a.global_account_ls_ratio, b.global_account_ls_ratio),
        (a.taker_buy_sell_vol_ratio, b.taker_buy_sell_vol_ratio),
    )
    return all((math.isnan(x) and math.isnan(y)) or x == y for x, y in pairs)


def _reject_unclosed_kline_rows(
    rows: list[RawKlineRow],
    *,
    symbol: str,
    dataset: KlineDataset,
    now_ms: int,
) -> None:
    for row in rows:
        decision_bar_ms = row.open_time_ms + HOUR_MS
        if decision_bar_ms > now_ms or row.close_time_ms >= now_ms:
            raise DataValidationError(
                f"{symbol} {dataset}: unclosed bar with Decision Bar {decision_bar_ms} "
                f"exceeds clock {now_ms}"
            )


def _fetch_hybrid_kline_stream(
    ctx: _SymbolFetchContext,
    *,
    dataset: KlineDataset,
    start_ms: int,
    end_ms: int,
) -> list[RawKlineRow]:
    vision_rows: list[RawKlineRow] = []
    today_start_ms = (ctx.now_ms // DAY_MS) * DAY_MS

    for year, month, m_start_ms, m_end_ms in _iter_months(start_ms, end_ms):
        ym = f"{year:04d}-{month:02d}"
        month_csv: str | None = None
        if m_end_ms <= today_start_ms:
            monthly_path = (
                f"data/futures/um/monthly/{dataset}/{ctx.symbol}/1h/{ctx.symbol}-1h-{ym}.zip"
            )
            month_csv = fetch_verified_vision_csv(ctx.http, ctx.endpoints, monthly_path)

        if month_csv is not None:
            parsed = parse_kline_csv(month_csv, source=f"{dataset}/{ctx.symbol}/{ym}")
            _reject_unclosed_kline_rows(
                parsed, symbol=ctx.symbol, dataset=dataset, now_ms=ctx.now_ms
            )
            vision_rows.extend(r for r in parsed if start_ms <= r.open_time_ms < end_ms)
            continue

        day_start = max(start_ms, m_start_ms)
        day_end = min(end_ms, m_end_ms)
        for ymd, _d_start_ms, d_end_ms in _iter_days(day_start, day_end):
            if d_end_ms > ctx.now_ms:
                continue
            daily_path = (
                f"data/futures/um/daily/{dataset}/{ctx.symbol}/1h/{ctx.symbol}-1h-{ymd}.zip"
            )
            day_csv = fetch_verified_vision_csv(ctx.http, ctx.endpoints, daily_path)
            if day_csv is not None:
                parsed = parse_kline_csv(day_csv, source=f"{dataset}/{ctx.symbol}/{ymd}")
                _reject_unclosed_kline_rows(
                    parsed, symbol=ctx.symbol, dataset=dataset, now_ms=ctx.now_ms
                )
                vision_rows.extend(r for r in parsed if start_ms <= r.open_time_ms < end_ms)

    check_strictly_increasing_ms(
        [r.open_time_ms for r in vision_rows],
        label=f"{ctx.symbol} {dataset}",
        unit="bar open time",
    )

    if ctx.exchange_spec is None:
        return vision_rows

    # Fill any uncovered recent gaps strictly inside the 30-day REST retention window.
    rest_window_start = max(start_ms, _ceil_hour_ms(ctx.now_ms - REST_RETENTION_MS))
    if rest_window_start >= end_ms:
        return vision_rows

    covered = {row.open_time_ms for row in vision_rows}
    gaps = _contiguous_hour_gaps(rest_window_start, end_ms, covered)
    if not gaps:
        return vision_rows

    rest_rows: list[RawKlineRow] = []
    for gap_start, gap_end in gaps:
        fetched = fetch_rest_klines(
            ctx.http,
            ctx.endpoints,
            symbol=ctx.symbol,
            pair=ctx.exchange_spec.pair,
            dataset=dataset,
            start_ms=gap_start,
            end_ms=gap_end,
        )
        check_strictly_increasing_ms(
            [r.open_time_ms for r in fetched],
            label=f"{ctx.symbol} rest:{dataset}",
            unit="bar open time",
        )
        rest_rows.extend(fetched)

    if not rest_rows:
        return vision_rows

    combined = vision_rows + rest_rows
    seen: set[int] = set()
    for row in combined:
        if row.open_time_ms in seen:
            raise DataValidationError(
                f"{ctx.symbol} {dataset}: duplicate bar open time {row.open_time_ms}"
            )
        seen.add(row.open_time_ms)
    combined.sort(key=lambda r: r.open_time_ms)
    return combined


def _fetch_hybrid_funding_stream(
    ctx: _SymbolFetchContext,
    *,
    start_ms: int,
    end_ms: int,
) -> list[RawFundingRow]:
    rows: list[RawFundingRow] = []
    today_start_ms = (ctx.now_ms // DAY_MS) * DAY_MS
    rest_floor_ms = ctx.now_ms - REST_RETENTION_MS

    for year, month, m_start_ms, m_end_ms in _iter_months(start_ms, end_ms + 1):
        ym = f"{year:04d}-{month:02d}"
        csv_text: str | None = None
        if m_end_ms <= today_start_ms:
            rel_path = (
                f"data/futures/um/monthly/fundingRate/{ctx.symbol}/"
                f"{ctx.symbol}-fundingRate-{ym}.zip"
            )
            csv_text = fetch_verified_vision_csv(ctx.http, ctx.endpoints, rel_path)

        if csv_text is not None:
            parsed = parse_funding_csv(csv_text, source=f"fundingRate/{ctx.symbol}/{ym}")
            for item in parsed:
                if item.funding_time_ms > ctx.now_ms:
                    raise DataValidationError(
                        f"{ctx.symbol} fundingRate/{ym}: future settlement time "
                        f"{item.funding_time_ms} exceeds clock {ctx.now_ms}"
                    )
            rows.extend(r for r in parsed if start_ms <= r.funding_time_ms <= end_ms)
            continue

        if ctx.exchange_spec is not None and (
            m_end_ms > today_start_ms or m_end_ms > rest_floor_ms
        ):
            q_start = max(start_ms, m_start_ms)
            # Allow Binance REST settlement jitter (+ms past exact UTC hour) up to clock now_ms.
            q_end = min(end_ms + FUNDING_SNAP_TOLERANCE_MS, m_end_ms - 1, ctx.now_ms)
            if q_start <= q_end:
                fetched = fetch_rest_funding_rates(
                    ctx.http,
                    ctx.endpoints,
                    symbol=ctx.symbol,
                    start_ms=q_start,
                    end_ms=q_end,
                )
                rows.extend(
                    r
                    for r in fetched
                    if snap_settlement_hour_ms(r.funding_time_ms, symbol=ctx.symbol) <= end_ms
                )

    return rows


def _fetch_hybrid_metrics_stream(
    ctx: _SymbolFetchContext,
    *,
    start_ms: int,
    end_ms: int,
) -> list[RawMetricRow]:
    vision_rows: list[RawMetricRow] = []
    day_scan_end_ms = end_ms + 1 if end_ms % DAY_MS == 0 else end_ms

    for ymd, _d_start_ms, d_end_ms in _iter_days(start_ms, day_scan_end_ms):
        if d_end_ms > ctx.now_ms:
            continue
        rel_path = f"data/futures/um/daily/metrics/{ctx.symbol}/{ctx.symbol}-metrics-{ymd}.zip"
        csv_text = fetch_verified_vision_csv(ctx.http, ctx.endpoints, rel_path)
        if csv_text is None:
            continue
        parsed = parse_metrics_csv(csv_text, source=f"metrics/{ctx.symbol}/{ymd}")
        for item in parsed:
            if item.metric_time_ms > ctx.now_ms:
                raise DataValidationError(
                    f"{ctx.symbol} metrics/{ymd}: future metric observation time "
                    f"{item.metric_time_ms} exceeds clock {ctx.now_ms}"
                )
        check_strictly_increasing_ms(
            [item.metric_time_ms for item in parsed],
            label=f"{ctx.symbol} metrics/{ymd}",
            unit="metric observation time",
        )
        for item in parsed:
            if not (start_ms < item.metric_time_ms <= end_ms):
                continue
            if vision_rows and _metric_rows_equal(vision_rows[-1], item):
                continue
            vision_rows.append(item)

    # Validate cross-file Vision metrics strictly before merging any REST gap-fill rows.
    validate_raw_metrics_5m(vision_rows, symbol=ctx.symbol, now_ms=ctx.now_ms)

    if ctx.exchange_spec is None:
        return vision_rows

    # Keep REST queries strictly within the 30-day Binance retention window.
    rest_window_start = max(start_ms, _ceil_hour_ms(ctx.now_ms - REST_RETENTION_MS))
    if rest_window_start >= end_ms:
        return vision_rows

    vision_times = {obs.metric_time_ms for obs in vision_rows}
    covered_hours = {((obs.metric_time_ms - 1) // HOUR_MS) * HOUR_MS for obs in vision_rows}
    gaps = _contiguous_hour_gaps(rest_window_start, end_ms, covered_hours)
    if not gaps:
        return vision_rows

    rest_rows: list[RawMetricRow] = []
    for gap_start, gap_end in gaps:
        # If the previous archive day ended at 23:55 (missing 00:00:00 at gap_start),
        # query gap_start inclusively so the 00:00:00 closing observation is not dropped.
        include_boundary = gap_start > start_ms and gap_start not in vision_times
        rest_rows.extend(
            fetch_rest_metrics_5m(
                ctx.http,
                ctx.endpoints,
                symbol=ctx.symbol,
                start_ms=gap_start,
                end_ms=gap_end,
                include_start=include_boundary,
            )
        )

    if not rest_rows:
        return vision_rows

    validate_raw_metrics_5m(rest_rows, symbol=ctx.symbol, now_ms=ctx.now_ms)

    merged_by_time: dict[int, RawMetricRow] = {row.metric_time_ms: row for row in vision_rows}
    for row in rest_rows:
        existing = merged_by_time.get(row.metric_time_ms)
        if existing is not None:
            if _metric_rows_equal(existing, row):
                continue
            raise DataValidationError(
                f"{ctx.symbol} metrics: conflicting duplicate metric observation time "
                f"{row.metric_time_ms}"
            )
        merged_by_time[row.metric_time_ms] = row
    return [merged_by_time[ts] for ts in sorted(merged_by_time)]


def _delisted_contract_spec(
    *,
    symbol: str,
    first_open_ms: int,
    last_decision_bar_ms: int,
    funding_interval_hours: int,
    synced_at_ms: int,
) -> ContractSpec:
    return ContractSpec(
        symbol=symbol,
        pair=symbol,
        contract_type="PERPETUAL",
        status="DELISTED",
        base_asset=symbol.removesuffix("USDT"),
        quote_asset="USDT",
        margin_asset="USDT",
        onboard_date_ms=first_open_ms,
        delivery_date_ms=last_decision_bar_ms,
        price_precision=0,
        quantity_precision=0,
        tick_size=math.nan,
        step_size=math.nan,
        min_qty=math.nan,
        min_notional=math.nan,
        maint_margin_percent=2.5,
        required_margin_percent=5.0,
        funding_interval_hours=funding_interval_hours,
        metadata_source="vision_delisted_inferred",
        synced_at_ms=synced_at_ms,
    )


def _delisted_margin_bracket(*, symbol: str, synced_at_ms: int) -> MarginBracket:
    return MarginBracket(
        symbol=symbol,
        bracket=1,
        initial_leverage=20,
        notional_floor=0.0,
        notional_cap=float("inf"),
        maint_margin_ratio=0.025,
        cum=0.0,
        bracket_source="delisted_default",
        synced_at_ms=synced_at_ms,
    )


def _merge_incremental_bars(
    *,
    store: ParquetMarketStore,
    symbol: str,
    new_bars: pd.DataFrame,
    existing_latest_ms: int,
) -> pd.DataFrame:
    """Validate seam continuity and merge newly fetched bars into touched month partitions."""
    first_new_open_ms = int(new_bars["open_time_ms"].iloc[0])
    if first_new_open_ms > existing_latest_ms:
        raise DataValidationError(
            f"{symbol} klines: incremental gap between committed Decision Bar "
            f"{existing_latest_ms} and fetched bar open time {first_new_open_ms}"
        )
    if first_new_open_ms < existing_latest_ms:
        raise DataValidationError(
            f"{symbol} klines: overlapping bar open time {first_new_open_ms} "
            f"before committed Decision Bar {existing_latest_ms}"
        )

    touched_months = sorted({year_month_from_ms(int(ms)) for ms in new_bars["open_time_ms"]})
    existing_parts = [store.read_bars_partition(symbol, ym) for ym in touched_months]
    non_empty = [df for df in existing_parts if not df.empty]
    if not non_empty:
        return new_bars

    merged = (
        pd.concat([*non_empty, new_bars], ignore_index=True)
        .sort_values("open_time_ms", kind="mergesort")
        .reset_index(drop=True)
    )
    opens = merged["open_time_ms"].to_numpy()
    diffs = opens[1:] - opens[:-1]
    if len(diffs) > 0 and not bool((diffs == HOUR_MS).all()):
        raise DataValidationError(
            f"{symbol} klines: merged incremental partition failed 1-hour continuity check"
        )
    return merged


def _merge_and_validate_incremental_funding(
    *,
    store: ParquetMarketStore,
    symbol: str,
    new_funding_rows: list[RawFundingRow],
    first_new_open_ms: int,
    last_decision_bar_ms: int,
    default_interval_hours: int,
    now_ms: int,
) -> pd.DataFrame:
    """Merge incremental Funding Settlement rows with touched month partitions and validate."""
    # Always validate ordering on the newly fetched slice before deduplicating the exact seam.
    check_strictly_increasing_ms(
        [row.funding_time_ms for row in new_funding_rows],
        label=f"{symbol} fundingRate",
        unit="settlement time",
    )

    touched_months = sorted(
        {
            year_month_from_ms(first_new_open_ms),
            year_month_from_ms(max(first_new_open_ms, last_decision_bar_ms - 1)),
            *(
                year_month_from_ms(snap_settlement_hour_ms(r.funding_time_ms, symbol=symbol))
                for r in new_funding_rows
            ),
        }
    )
    existing_parts = [store.read_funding_partition(symbol, ym) for ym in touched_months]
    existing_non_empty = [df for df in existing_parts if not df.empty]

    existing_rows: list[RawFundingRow] = []
    if existing_non_empty:
        existing_df = (
            pd.concat(existing_non_empty, ignore_index=True)
            .sort_values("funding_time_ms", kind="mergesort")
            .reset_index(drop=True)
        )
        for row in existing_df.itertuples(index=False):
            existing_rows.append(
                RawFundingRow(
                    funding_time_ms=int(row.funding_time_ms),
                    funding_rate=float(row.funding_rate),
                    funding_interval_hours=int(row.funding_interval_hours),
                )
            )

    last_existing_ms = existing_rows[-1].funding_time_ms if existing_rows else None
    dedup_new: list[RawFundingRow] = []
    for row in new_funding_rows:
        snapped = snap_settlement_hour_ms(row.funding_time_ms, symbol=symbol)
        if last_existing_ms is not None and snapped == last_existing_ms:
            continue
        dedup_new.append(row)

    combined_rows = existing_rows + dedup_new

    if existing_rows:
        touched_bars = [store.read_bars_partition(symbol, ym) for ym in touched_months]
        non_empty_bars = [df for df in touched_bars if not df.empty]
        validation_start_ms = (
            int(non_empty_bars[0]["open_time_ms"].min())
            if non_empty_bars
            else existing_rows[0].funding_time_ms
        )
    else:
        validation_start_ms = first_new_open_ms

    return build_validated_funding_frame(
        symbol=symbol,
        rows=combined_rows,
        first_open_ms=validation_start_ms,
        last_decision_bar_ms=last_decision_bar_ms,
        default_interval_hours=default_interval_hours,
        now_ms=now_ms,
    )


def _plan_symbol_window(
    *,
    symbol: str,
    config: DataSyncConfig,
    default_start_ms: int,
    end_ms: int,
    existing_earliest_ms: int | None,
    existing_latest_ms: int | None,
) -> tuple[int, int, bool] | None:
    """Resolve `(fetch_start_ms, fetch_end_ms, incremental)` or return None if up to date."""
    if existing_latest_ms is None or config.force:
        return default_start_ms, end_ms, False

    if config.start_utc is None:
        if existing_latest_ms >= end_ms:
            return None
        return existing_latest_ms, end_ms, True

    if default_start_ms > existing_latest_ms:
        raise DataValidationError(
            f"{symbol} klines: requested start {default_start_ms} leaves a gap after "
            f"committed Decision Bar {existing_latest_ms}"
        )

    if existing_earliest_ms is not None and default_start_ms >= existing_earliest_ms:
        if existing_latest_ms >= end_ms:
            return None
        return existing_latest_ms, end_ms, True

    # Backfilling earlier history before existing_earliest_ms: extend end through
    # existing_latest_ms so overlapping later months are never truncated.
    return default_start_ms, max(end_ms, existing_latest_ms), False


def sync_usdm_data(
    config: DataSyncConfig,
    *,
    http: HttpTransport,
    clock: Clock,
) -> DataSyncReport:
    """End-to-end sync of Binance USD-M archives, REST gap-fill, validation, and Parquet store."""
    now_utc = clock.now_utc()
    now_ms = to_utc_ms(now_utc)
    latest_closed_ms = _floor_hour_ms(now_ms)

    if config.end_utc is not None:
        raw_end_ms = to_utc_ms(config.end_utc)
        if raw_end_ms > now_ms:
            raise DataValidationError(
                f"Requested end time {config.end_utc.isoformat()} "
                f"exceeds clock {now_utc.isoformat()}"
            )
        end_ms = _floor_hour_ms(raw_end_ms)
    else:
        end_ms = latest_closed_ms

    default_start_ms = _floor_hour_ms(
        to_utc_ms(config.start_utc if config.start_utc is not None else _DEFAULT_START_UTC)
    )
    if config.start_utc is not None and default_start_ms >= end_ms:
        raise ValueError("start_utc must precede the effective closed end Decision Bar")

    store = ParquetMarketStore(config.store_dir)
    funding_intervals = fetch_funding_intervals(http, config.endpoints)
    exchange_specs = fetch_exchange_contract_specs(
        http,
        config.endpoints,
        funding_intervals=funding_intervals,
        synced_at_ms=now_ms,
    )
    margin_brackets_map = fetch_margin_brackets(
        http,
        config.endpoints,
        exchange_specs=exchange_specs,
        synced_at_ms=now_ms,
    )

    explicit_mode = config.symbols is not None
    target_symbols = (
        config.symbols
        if config.symbols is not None
        else discover_usdm_perpetual_symbols(
            http,
            config.endpoints,
            exchange_symbols=exchange_specs,
        )
    )

    synced_symbols: list[str] = []
    skipped_symbols: list[str] = []
    symbol_reports: list[SymbolSyncReport] = []
    contracts_to_write: list[ContractSpec] = []
    brackets_to_write: list[MarginBracket] = []
    effective_starts_used: list[int] = []

    with store.transaction() as tx:
        for symbol in target_symbols:
            exchange_spec = exchange_specs.get(symbol)
            existing_latest_ms = None if config.force else store.latest_decision_bar_ms(symbol)
            existing_earliest_ms = None if config.force else store.earliest_open_ms(symbol)

            plan = _plan_symbol_window(
                symbol=symbol,
                config=config,
                default_start_ms=default_start_ms,
                end_ms=end_ms,
                existing_earliest_ms=existing_earliest_ms,
                existing_latest_ms=existing_latest_ms,
            )
            if plan is None:
                skipped_symbols.append(symbol)
                symbol_reports.append(
                    SymbolSyncReport(
                        symbol=symbol,
                        status="up_to_date",
                        bars_written=0,
                        funding_rows_written=0,
                        first_open_ms=existing_earliest_ms,
                        last_decision_bar_ms=existing_latest_ms,
                        metrics_available_bars=0,
                        metrics_missing_bars=0,
                    )
                )
                if exchange_spec is not None:
                    contracts_to_write.append(exchange_spec)
                if symbol in margin_brackets_map:
                    brackets_to_write.extend(margin_brackets_map[symbol])
                continue

            sym_start_ms, sym_end_ms, incremental = plan
            if sym_start_ms >= sym_end_ms:
                raise ValueError(
                    f"{symbol}: start time {sym_start_ms} must precede end Decision Bar "
                    f"{sym_end_ms}"
                )
            effective_starts_used.append(sym_start_ms)

            fetch_ctx = _SymbolFetchContext(
                http=http,
                endpoints=config.endpoints,
                symbol=symbol,
                exchange_spec=exchange_spec,
                now_ms=now_ms,
            )
            klines = _fetch_hybrid_kline_stream(
                fetch_ctx, dataset="klines", start_ms=sym_start_ms, end_ms=sym_end_ms
            )
            if not klines:
                if explicit_mode:
                    start_iso_err = datetime.fromtimestamp(sym_start_ms / 1000, tz=UTC).isoformat()
                    end_iso_err = datetime.fromtimestamp(sym_end_ms / 1000, tz=UTC).isoformat()
                    raise DataValidationError(
                        f"{symbol}: no kline data found in requested window "
                        f"[{start_iso_err}, {end_iso_err})"
                    )
                skipped_symbols.append(symbol)
                symbol_reports.append(
                    SymbolSyncReport(
                        symbol=symbol,
                        status="skipped_no_data_in_range",
                        bars_written=0,
                        funding_rows_written=0,
                        first_open_ms=None,
                        last_decision_bar_ms=None,
                        metrics_available_bars=0,
                        metrics_missing_bars=0,
                    )
                )
                continue

            mark_klines = _fetch_hybrid_kline_stream(
                fetch_ctx, dataset="markPriceKlines", start_ms=sym_start_ms, end_ms=sym_end_ms
            )
            index_klines = _fetch_hybrid_kline_stream(
                fetch_ctx, dataset="indexPriceKlines", start_ms=sym_start_ms, end_ms=sym_end_ms
            )
            premium_klines = _fetch_hybrid_kline_stream(
                fetch_ctx, dataset="premiumIndexKlines", start_ms=sym_start_ms, end_ms=sym_end_ms
            )
            metrics_5m = _fetch_hybrid_metrics_stream(
                fetch_ctx, start_ms=sym_start_ms, end_ms=sym_end_ms
            )

            new_bars_frame = build_validated_bars_1h_frame(
                symbol=symbol,
                klines=klines,
                mark_klines=mark_klines,
                index_klines=index_klines,
                premium_klines=premium_klines,
                metrics_5m=metrics_5m,
                now_ms=now_ms,
            )

            first_open_ms = int(new_bars_frame["open_time_ms"].iloc[0])
            last_decision_bar_ms = int(new_bars_frame["decision_bar_ms"].iloc[-1])

            if exchange_spec is not None and exchange_spec.status == "TRADING":
                if exchange_spec.onboard_date_ms is not None:
                    expected_first_ms = max(
                        sym_start_ms, _ceil_hour_ms(exchange_spec.onboard_date_ms)
                    )
                    if first_open_ms > expected_first_ms:
                        raise DataValidationError(
                            f"{symbol} klines: leading gap for active TRADING contract "
                            f"(first bar open {first_open_ms} > expected {expected_first_ms})"
                        )
                if last_decision_bar_ms < sym_end_ms:
                    raise DataValidationError(
                        f"{symbol} klines: trailing gap for active TRADING contract "
                        f"(last Decision Bar {last_decision_bar_ms} < expected {sym_end_ms})"
                    )

            funding_rows = _fetch_hybrid_funding_stream(
                fetch_ctx, start_ms=first_open_ms, end_ms=last_decision_bar_ms
            )
            default_interval_h = funding_intervals.get(symbol, 8)

            if incremental and existing_latest_ms is not None:
                bars_to_commit = _merge_incremental_bars(
                    store=store,
                    symbol=symbol,
                    new_bars=new_bars_frame,
                    existing_latest_ms=existing_latest_ms,
                )
                funding_to_commit = _merge_and_validate_incremental_funding(
                    store=store,
                    symbol=symbol,
                    new_funding_rows=funding_rows,
                    first_new_open_ms=first_open_ms,
                    last_decision_bar_ms=last_decision_bar_ms,
                    default_interval_hours=default_interval_h,
                    now_ms=now_ms,
                )
            else:
                bars_to_commit = new_bars_frame
                funding_to_commit = build_validated_funding_frame(
                    symbol=symbol,
                    rows=funding_rows,
                    first_open_ms=first_open_ms,
                    last_decision_bar_ms=last_decision_bar_ms,
                    default_interval_hours=default_interval_h,
                    now_ms=now_ms,
                )

            tx.prepare_symbol_partitions(
                symbol=symbol,
                bars_frame=bars_to_commit,
                funding_frame=funding_to_commit,
            )

            spec = exchange_spec
            if spec is None:
                inferred_interval = (
                    int(funding_to_commit["funding_interval_hours"].iloc[-1])
                    if not funding_to_commit.empty
                    else default_interval_h
                )
                spec = _delisted_contract_spec(
                    symbol=symbol,
                    first_open_ms=first_open_ms,
                    last_decision_bar_ms=last_decision_bar_ms,
                    funding_interval_hours=inferred_interval,
                    synced_at_ms=now_ms,
                )
            contracts_to_write.append(spec)

            sym_brackets = margin_brackets_map.get(symbol)
            if sym_brackets:
                brackets_to_write.extend(sym_brackets)
            elif exchange_spec is None:
                brackets_to_write.append(
                    _delisted_margin_bracket(symbol=symbol, synced_at_ms=now_ms)
                )

            avail_bars = int((new_bars_frame["metrics_sample_count"] > 0).sum())
            missing_bars = len(new_bars_frame) - avail_bars
            synced_symbols.append(symbol)
            symbol_reports.append(
                SymbolSyncReport(
                    symbol=symbol,
                    status="synced",
                    bars_written=len(new_bars_frame),
                    funding_rows_written=len(funding_rows),
                    first_open_ms=first_open_ms,
                    last_decision_bar_ms=last_decision_bar_ms,
                    metrics_available_bars=avail_bars,
                    metrics_missing_bars=missing_bars,
                )
            )

        synced_at_iso = now_utc.isoformat().replace("+00:00", "Z")
        report_start_ms = min(effective_starts_used) if effective_starts_used else default_start_ms
        start_iso = (
            datetime.fromtimestamp(report_start_ms / 1000, tz=UTC)
            .isoformat()
            .replace("+00:00", "Z")
        )
        end_iso = datetime.fromtimestamp(end_ms / 1000, tz=UTC).isoformat().replace("+00:00", "Z")

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "synced_at_utc": synced_at_iso,
            "start_utc": start_iso,
            "end_utc": end_iso,
            "discovered_symbols": list(target_symbols),
            "synced_symbols": synced_symbols,
            "skipped_symbols": skipped_symbols,
        }
        tx.prepare_metadata(
            contracts=contracts_to_write,
            brackets=brackets_to_write,
            manifest=manifest,
        )
        tx.commit()

    return DataSyncReport(
        store_dir=str(store.root_dir),
        synced_at_utc=synced_at_iso,
        start_utc=start_iso,
        end_utc=end_iso,
        discovered_symbols=target_symbols,
        synced_symbols=tuple(synced_symbols),
        skipped_symbols=tuple(skipped_symbols),
        symbol_reports=tuple(symbol_reports),
        contract_metadata_count=len(contracts_to_write),
        margin_bracket_count=len(brackets_to_write),
    )
