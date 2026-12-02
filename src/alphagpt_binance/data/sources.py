"""Binance Vision archive and Binance USD-M public REST ingestion over HttpTransport."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from alphagpt_binance.data.models import (
    HOUR_MS,
    ArchiveChecksumError,
    ContractSpec,
    DataEndpoints,
    DataValidationError,
    KlineDataset,
    MarginBracket,
)
from alphagpt_binance.runtime.http import HttpRequest, HttpTransport

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_KLINE_HEADER_TOKENS = frozenset({"open_time", "open"})
_FUNDING_HEADER_TOKENS = frozenset({"calc_time", "funding_time"})
_METRICS_HEADER_TOKENS = frozenset({"create_time", "symbol"})

_REST_KLINE_ROUTES: dict[KlineDataset, tuple[str, str]] = {
    "klines": ("/fapi/v1/klines", "symbol"),
    "markPriceKlines": ("/fapi/v1/markPriceKlines", "symbol"),
    "indexPriceKlines": ("/fapi/v1/indexPriceKlines", "pair"),
    "premiumIndexKlines": ("/fapi/v1/premiumIndexKlines", "symbol"),
}


@dataclass(frozen=True, slots=True)
class RawKlineRow:
    """Parsed 1-hour kline bar prior to cross-stream validation."""

    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time_ms: int
    quote_volume: float
    trade_count: int
    taker_buy_volume: float
    taker_buy_quote_volume: float


@dataclass(frozen=True, slots=True)
class RawFundingRow:
    """Parsed Funding Settlement record prior to coverage validation."""

    funding_time_ms: int
    funding_rate: float
    funding_interval_hours: int | None


@dataclass(frozen=True, slots=True)
class RawMetricRow:
    """Parsed 5-minute derivative metrics observation."""

    metric_time_ms: int
    open_interest: float
    open_interest_value: float
    top_trader_account_ls_ratio: float
    top_trader_position_ls_ratio: float
    global_account_ls_ratio: float
    taker_buy_sell_vol_ratio: float


def is_usdm_usdt_perpetual_symbol(symbol: str) -> bool:
    """Return True when a Binance Vision prefix name is a USDT-margined perpetual contract."""
    clean = symbol.strip().upper()
    return bool(clean) and clean.endswith("USDT") and "_" not in clean


def _parse_s3_common_prefixes(xml_bytes: bytes, prefix: str) -> tuple[list[str], str | None]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DataValidationError(f"Malformed S3 bucket listing XML: {exc}") from exc

    def _local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    found: list[str] = []
    is_truncated = False
    next_token: str | None = None

    for child in root:
        name = _local_name(child.tag)
        if name == "IsTruncated" and child.text is not None:
            is_truncated = child.text.strip().lower() == "true"
        elif name == "NextContinuationToken" and child.text is not None:
            next_token = child.text.strip() or None
        elif name == "CommonPrefixes":
            for sub in child:
                if _local_name(sub.tag) == "Prefix" and sub.text is not None:
                    raw = sub.text.strip()
                    if raw.startswith(prefix):
                        candidate = raw[len(prefix) :].strip("/")
                        if candidate:
                            found.append(candidate)

    return found, (next_token if is_truncated else None)


def _list_s3_prefix_symbols(
    http: HttpTransport,
    endpoints: DataEndpoints,
    prefix: str,
) -> list[str]:
    symbols: list[str] = []
    continuation_token: str | None = None

    while True:
        params: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "delimiter": "/",
        }
        if continuation_token is not None:
            params["continuation-token"] = continuation_token

        response = http.send(HttpRequest(method="GET", url=endpoints.vision_s3_url, params=params))
        response.raise_for_status()
        page_symbols, next_token = _parse_s3_common_prefixes(response.body, prefix)
        symbols.extend(page_symbols)
        if next_token is None:
            break
        continuation_token = next_token

    return symbols


def discover_usdm_perpetual_symbols(
    http: HttpTransport,
    endpoints: DataEndpoints | None = None,
    *,
    exchange_symbols: dict[str, ContractSpec] | None = None,
) -> tuple[str, ...]:
    """Discover all historical USD-M USDT perpetual contracts including delisted ones."""
    resolved_endpoints = endpoints if endpoints is not None else DataEndpoints()
    discovered: set[str] = set()
    for prefix in ("data/futures/um/monthly/klines/", "data/futures/um/daily/klines/"):
        for raw_symbol in _list_s3_prefix_symbols(http, resolved_endpoints, prefix):
            if is_usdm_usdt_perpetual_symbol(raw_symbol):
                discovered.add(raw_symbol.upper())

    if exchange_symbols is not None:
        for sym, spec in exchange_symbols.items():
            if spec.contract_type == "PERPETUAL" and spec.quote_asset == "USDT":
                discovered.add(sym.upper())

    return tuple(sorted(discovered))


def _parse_checksum_digest(checksum_bytes: bytes, *, expected_filename: str, url: str) -> str:
    text = checksum_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ArchiveChecksumError(f"Empty SHA256 checksum file for {url}")
    first_line = text.splitlines()[0].strip()
    parts = first_line.split()
    digest = parts[0]
    if not _SHA256_RE.match(digest):
        raise ArchiveChecksumError(f"Malformed SHA256 checksum digest in {url}: {first_line!r}")
    if len(parts) >= 2:
        listed_name = parts[1].lstrip("*").rsplit("/", 1)[-1]
        if listed_name != expected_filename:
            raise ArchiveChecksumError(
                f"Checksum filename mismatch in {url}: expected {expected_filename!r}, "
                f"got {listed_name!r}"
            )
    return digest.lower()


def fetch_verified_vision_csv(
    http: HttpTransport,
    endpoints: DataEndpoints,
    rel_path: str,
) -> str | None:
    """Download a Binance Vision ZIP archive, verify its SHA256 checksum, and return CSV text.

    Returns None only when the archive itself returns HTTP 404.
    """
    clean_rel = rel_path.lstrip("/")
    zip_url = f"{endpoints.vision_base_url}/{clean_rel}"
    zip_resp = http.send(HttpRequest(method="GET", url=zip_url))
    if zip_resp.status_code == 404:
        return None
    zip_resp.raise_for_status()

    checksum_url = f"{zip_url}.CHECKSUM"
    checksum_resp = http.send(HttpRequest(method="GET", url=checksum_url))
    if checksum_resp.status_code == 404:
        raise ArchiveChecksumError(f"Missing SHA256 checksum file for archive {zip_url}")
    checksum_resp.raise_for_status()

    expected_filename = clean_rel.rsplit("/", 1)[-1]
    expected_digest = _parse_checksum_digest(
        checksum_resp.body,
        expected_filename=expected_filename,
        url=checksum_url,
    )
    actual_digest = hashlib.sha256(zip_resp.body).hexdigest().lower()
    if actual_digest != expected_digest:
        raise ArchiveChecksumError(
            f"SHA256 verification failed for {zip_url}: expected {expected_digest}, "
            f"got {actual_digest}"
        )

    try:
        with zipfile.ZipFile(io.BytesIO(zip_resp.body)) as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if len(csv_members) != 1:
                raise ArchiveChecksumError(
                    f"Expected exactly 1 CSV entry in {zip_url}, found {len(csv_members)}"
                )
            return zf.read(csv_members[0]).decode("utf-8")
    except zipfile.BadZipFile as exc:
        raise ArchiveChecksumError(f"Corrupted ZIP archive at {zip_url}: {exc}") from exc


def _parse_float_required(raw: str, *, field_name: str, source: str) -> float:
    text = raw.strip()
    if not text:
        raise DataValidationError(f"Missing numeric value for {field_name} in {source}")
    try:
        val = float(text)
    except ValueError as exc:
        raise DataValidationError(f"Invalid float for {field_name} in {source}: {raw!r}") from exc
    if not math.isfinite(val):
        raise DataValidationError(f"Non-finite float for {field_name} in {source}: {raw!r}")
    return val


def _parse_float_optional(raw: str, *, field_name: str, source: str) -> float:
    text = raw.strip()
    if not text or text.lower() in {"nan", "null", "none"}:
        return math.nan
    try:
        val = float(text)
    except ValueError as exc:
        raise DataValidationError(f"Invalid float for {field_name} in {source}: {raw!r}") from exc
    if math.isinf(val):
        raise DataValidationError(f"Infinite float for {field_name} in {source}: {raw!r}")
    return val


def _parse_int_required(raw: str, *, field_name: str, source: str) -> int:
    text = raw.strip()
    if not text:
        raise DataValidationError(f"Missing integer value for {field_name} in {source}")
    try:
        return int(text)
    except ValueError as exc:
        raise DataValidationError(f"Invalid integer for {field_name} in {source}: {raw!r}") from exc


def _parse_kline_fields(cols: Sequence[Any], *, source: str) -> RawKlineRow:
    if len(cols) < 11:
        raise DataValidationError(f"Expected at least 11 columns in kline row from {source}")
    return RawKlineRow(
        open_time_ms=_parse_int_required(str(cols[0]), field_name="open_time", source=source),
        open=_parse_float_required(str(cols[1]), field_name="open", source=source),
        high=_parse_float_required(str(cols[2]), field_name="high", source=source),
        low=_parse_float_required(str(cols[3]), field_name="low", source=source),
        close=_parse_float_required(str(cols[4]), field_name="close", source=source),
        volume=_parse_float_required(str(cols[5]), field_name="volume", source=source),
        close_time_ms=_parse_int_required(str(cols[6]), field_name="close_time", source=source),
        quote_volume=_parse_float_required(str(cols[7]), field_name="quote_volume", source=source),
        trade_count=_parse_int_required(str(cols[8]), field_name="trade_count", source=source),
        taker_buy_volume=_parse_float_required(
            str(cols[9]), field_name="taker_buy_volume", source=source
        ),
        taker_buy_quote_volume=_parse_float_required(
            str(cols[10]), field_name="taker_buy_quote_volume", source=source
        ),
    )


def parse_kline_csv(csv_text: str, *, source: str) -> list[RawKlineRow]:
    """Parse Binance Vision kline CSV rows (supporting both headed and headerless files)."""
    rows: list[RawKlineRow] = []
    reader = csv.reader(io.StringIO(csv_text))
    for line_idx, cols in enumerate(reader):
        if not cols or not any(cell.strip() for cell in cols):
            continue
        if line_idx == 0 and cols[0].strip().lower() in _KLINE_HEADER_TOKENS:
            continue
        rows.append(_parse_kline_fields(cols, source=source))
    return rows


def parse_funding_csv(csv_text: str, *, source: str) -> list[RawFundingRow]:
    """Parse Binance Vision fundingRate CSV rows."""
    rows: list[RawFundingRow] = []
    reader = csv.reader(io.StringIO(csv_text))
    for line_idx, cols in enumerate(reader):
        if not cols or not any(cell.strip() for cell in cols):
            continue
        if line_idx == 0 and cols[0].strip().lower() in _FUNDING_HEADER_TOKENS:
            continue
        if len(cols) < 3:
            raise DataValidationError(
                f"Expected 3 columns in fundingRate CSV {source}, got {len(cols)}"
            )
        calc_ms = _parse_int_required(cols[0], field_name="calc_time", source=source)
        interval_raw = cols[1].strip()
        interval_hours = (
            _parse_int_required(interval_raw, field_name="funding_interval_hours", source=source)
            if interval_raw
            else None
        )
        rate = _parse_float_required(cols[2], field_name="last_funding_rate", source=source)
        rows.append(
            RawFundingRow(
                funding_time_ms=calc_ms,
                funding_rate=rate,
                funding_interval_hours=interval_hours,
            )
        )
    return rows


def _parse_metric_time_ms(raw: str, *, source: str) -> int:
    text = raw.strip()
    if not text:
        raise DataValidationError(f"Empty metric observation time in {source}")
    if text.isdigit():
        return int(text)
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DataValidationError(
            f"Unparseable metric observation time in {source}: {raw!r}"
        ) from exc
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return round(dt.timestamp() * 1000)


def parse_metrics_csv(csv_text: str, *, source: str) -> list[RawMetricRow]:
    """Parse Binance Vision 5-minute derivative metrics CSV rows (preserving missing as NaN)."""
    rows: list[RawMetricRow] = []
    reader = csv.reader(io.StringIO(csv_text))
    for line_idx, cols in enumerate(reader):
        if not cols or not any(cell.strip() for cell in cols):
            continue
        if line_idx == 0 and cols[0].strip().lower() in _METRICS_HEADER_TOKENS:
            continue
        if len(cols) < 8:
            raise DataValidationError(
                f"Expected 8 columns in metrics CSV {source}, got {len(cols)}"
            )
        rows.append(
            RawMetricRow(
                metric_time_ms=_parse_metric_time_ms(cols[0], source=source),
                open_interest=_parse_float_optional(
                    cols[2], field_name="sum_open_interest", source=source
                ),
                open_interest_value=_parse_float_optional(
                    cols[3], field_name="sum_open_interest_value", source=source
                ),
                top_trader_account_ls_ratio=_parse_float_optional(
                    cols[4], field_name="count_toptrader_long_short_ratio", source=source
                ),
                top_trader_position_ls_ratio=_parse_float_optional(
                    cols[5], field_name="sum_toptrader_long_short_ratio", source=source
                ),
                global_account_ls_ratio=_parse_float_optional(
                    cols[6], field_name="count_long_short_ratio", source=source
                ),
                taker_buy_sell_vol_ratio=_parse_float_optional(
                    cols[7], field_name="sum_taker_long_short_vol_ratio", source=source
                ),
            )
        )
    return rows


def fetch_funding_intervals(
    http: HttpTransport,
    endpoints: DataEndpoints,
) -> dict[str, int]:
    """Fetch per-contract Funding Settlement intervals from public `/fapi/v1/fundingInfo`."""
    url = f"{endpoints.rest_base_url}/fapi/v1/fundingInfo"
    resp = http.send(HttpRequest(method="GET", url=url))
    if resp.status_code == 404:
        return {}
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise DataValidationError("Expected list payload from /fapi/v1/fundingInfo")
    intervals: dict[str, int] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        sym = str(entry.get("symbol", "")).upper()
        raw_interval = entry.get("fundingIntervalHours")
        if sym and raw_interval is not None:
            interval = int(raw_interval)
            if interval <= 0:
                raise DataValidationError(
                    f"Invalid fundingIntervalHours for {sym}: {raw_interval!r}"
                )
            intervals[sym] = interval
    return intervals


def fetch_exchange_contract_specs(
    http: HttpTransport,
    endpoints: DataEndpoints,
    *,
    funding_intervals: dict[str, int],
    synced_at_ms: int,
) -> dict[str, ContractSpec]:
    """Fetch active contract trading rules from public `/fapi/v1/exchangeInfo`."""
    url = f"{endpoints.rest_base_url}/fapi/v1/exchangeInfo"
    resp = http.send(HttpRequest(method="GET", url=url))
    resp.raise_for_status()
    payload = resp.json()
    raw_symbols = payload.get("symbols") if isinstance(payload, dict) else None
    if not isinstance(raw_symbols, list):
        raise DataValidationError("Malformed /fapi/v1/exchangeInfo payload: missing symbols list")

    specs: dict[str, ContractSpec] = {}
    for item in raw_symbols:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", "")).upper()
        if not symbol:
            continue

        tick_size = math.nan
        step_size = math.nan
        min_qty = math.nan
        min_notional = math.nan
        for flt in item.get("filters", []):
            if not isinstance(flt, dict):
                continue
            ftype = flt.get("filterType")
            if ftype == "PRICE_FILTER" and "tickSize" in flt:
                tick_size = float(flt["tickSize"])
            elif ftype == "LOT_SIZE":
                if "stepSize" in flt:
                    step_size = float(flt["stepSize"])
                if "minQty" in flt:
                    min_qty = float(flt["minQty"])
            elif ftype == "MIN_NOTIONAL" and "notional" in flt:
                min_notional = float(flt["notional"])

        maint_pct = float(item.get("maintMarginPercent", 2.5))
        req_pct = float(item.get("requiredMarginPercent", 5.0))
        onboard_raw = item.get("onboardDate")
        delivery_raw = item.get("deliveryDate")

        specs[symbol] = ContractSpec(
            symbol=symbol,
            pair=str(item.get("pair", symbol)).upper(),
            contract_type=str(item.get("contractType", "PERPETUAL")).upper(),
            status=str(item.get("status", "TRADING")).upper(),
            base_asset=str(item.get("baseAsset", symbol.removesuffix("USDT"))).upper(),
            quote_asset=str(item.get("quoteAsset", "USDT")).upper(),
            margin_asset=str(item.get("marginAsset", "USDT")).upper(),
            onboard_date_ms=int(onboard_raw) if onboard_raw is not None else None,
            delivery_date_ms=int(delivery_raw) if delivery_raw is not None else None,
            price_precision=int(item.get("pricePrecision", 0)),
            quantity_precision=int(item.get("quantityPrecision", 0)),
            tick_size=tick_size,
            step_size=step_size,
            min_qty=min_qty,
            min_notional=min_notional,
            maint_margin_percent=maint_pct,
            required_margin_percent=req_pct,
            funding_interval_hours=funding_intervals.get(symbol, 8),
            metadata_source="exchange_info",
            synced_at_ms=synced_at_ms,
        )
    return specs


def _fallback_margin_brackets_from_specs(
    specs: dict[str, ContractSpec],
    *,
    synced_at_ms: int,
) -> dict[str, list[MarginBracket]]:
    fallback: dict[str, list[MarginBracket]] = {}
    for sym, spec in specs.items():
        initial_lev = (
            max(1, round(100.0 / spec.required_margin_percent))
            if spec.required_margin_percent > 0.0
            else 20
        )
        maint_ratio = (
            spec.maint_margin_percent / 100.0 if spec.maint_margin_percent > 0.0 else 0.025
        )
        fallback[sym] = [
            MarginBracket(
                symbol=sym,
                bracket=1,
                initial_leverage=initial_lev,
                notional_floor=0.0,
                notional_cap=float("inf"),
                maint_margin_ratio=maint_ratio,
                cum=0.0,
                bracket_source="exchange_info_fallback",
                synced_at_ms=synced_at_ms,
            )
        ]
    return fallback


def fetch_margin_brackets(
    http: HttpTransport,
    endpoints: DataEndpoints,
    *,
    exchange_specs: dict[str, ContractSpec],
    synced_at_ms: int,
) -> dict[str, list[MarginBracket]]:
    """Fetch tiered maintenance-margin brackets, falling back to exchangeInfo on 400/401/403/404."""
    url = f"{endpoints.rest_base_url}/fapi/v1/leverageBracket"
    resp = http.send(HttpRequest(method="GET", url=url))
    if resp.status_code in {400, 401, 403, 404}:
        return _fallback_margin_brackets_from_specs(exchange_specs, synced_at_ms=synced_at_ms)
    resp.raise_for_status()

    payload = resp.json()
    entries: list[Any]
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict) and isinstance(payload.get("brackets"), list):
        entries = [payload]
    else:
        raise DataValidationError("Malformed /fapi/v1/leverageBracket payload")

    brackets_by_symbol: dict[str, list[MarginBracket]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sym = str(entry.get("symbol", "")).upper()
        raw_tiers = entry.get("brackets")
        if not sym or not isinstance(raw_tiers, list):
            continue
        parsed_tiers: list[MarginBracket] = []
        for tier in raw_tiers:
            if not isinstance(tier, dict):
                continue
            parsed_tiers.append(
                MarginBracket(
                    symbol=sym,
                    bracket=int(tier["bracket"]),
                    initial_leverage=int(tier["initialLeverage"]),
                    notional_floor=float(tier["notionalFloor"]),
                    notional_cap=float(tier["notionalCap"]),
                    maint_margin_ratio=float(tier["maintMarginRatio"]),
                    cum=float(tier.get("cum", 0.0)),
                    bracket_source="exchange_brackets",
                    synced_at_ms=synced_at_ms,
                )
            )
        if parsed_tiers:
            parsed_tiers.sort(key=lambda b: b.bracket)
            brackets_by_symbol[sym] = parsed_tiers

    fallback = _fallback_margin_brackets_from_specs(exchange_specs, synced_at_ms=synced_at_ms)
    for sym, tiers in fallback.items():
        brackets_by_symbol.setdefault(sym, tiers)
    return brackets_by_symbol


def fetch_rest_klines(
    http: HttpTransport,
    endpoints: DataEndpoints,
    *,
    symbol: str,
    pair: str,
    dataset: KlineDataset,
    start_ms: int,
    end_ms: int,
) -> list[RawKlineRow]:
    """Fetch paginated 1-hour kline bars over `[start_ms, end_ms)` from Binance USD-M REST."""
    if start_ms >= end_ms:
        return []
    path, param_name = _REST_KLINE_ROUTES[dataset]
    url = f"{endpoints.rest_base_url}{path}"
    target_id = pair if param_name == "pair" else symbol
    end_inclusive_ms = end_ms - 1

    rows: list[RawKlineRow] = []
    cursor_ms = start_ms
    source = f"rest:{dataset}/{symbol}"

    while cursor_ms <= end_inclusive_ms:
        resp = http.send(
            HttpRequest(
                method="GET",
                url=url,
                params={
                    param_name: target_id,
                    "interval": "1h",
                    "startTime": str(cursor_ms),
                    "endTime": str(end_inclusive_ms),
                    "limit": "1500",
                },
            )
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise DataValidationError(f"Expected JSON list from {source}")
        if not payload:
            break

        page_rows: list[RawKlineRow] = []
        for item in payload:
            if not isinstance(item, list):
                raise DataValidationError(f"Malformed kline row from {source}")
            page_rows.append(_parse_kline_fields(item, source=source))

        rows.extend(page_rows)
        next_cursor = page_rows[-1].open_time_ms + HOUR_MS
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor

    return rows


def fetch_rest_funding_rates(
    http: HttpTransport,
    endpoints: DataEndpoints,
    *,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[RawFundingRow]:
    """Fetch paginated Funding Settlement history over `[start_ms, end_ms]` from USD-M REST."""
    if start_ms > end_ms:
        return []
    url = f"{endpoints.rest_base_url}/fapi/v1/fundingRate"
    source = f"rest:fundingRate/{symbol}"
    rows: list[RawFundingRow] = []
    cursor_ms = start_ms

    while cursor_ms <= end_ms:
        resp = http.send(
            HttpRequest(
                method="GET",
                url=url,
                params={
                    "symbol": symbol,
                    "startTime": str(cursor_ms),
                    "endTime": str(end_ms),
                    "limit": "1000",
                },
            )
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise DataValidationError(f"Expected JSON list from {source}")
        if not payload:
            break

        page_rows: list[RawFundingRow] = []
        for entry in payload:
            if not isinstance(entry, dict):
                raise DataValidationError(f"Malformed funding row from {source}")
            ft_ms = int(entry["fundingTime"])
            rate = _parse_float_required(
                str(entry["fundingRate"]), field_name="fundingRate", source=source
            )
            page_rows.append(
                RawFundingRow(
                    funding_time_ms=ft_ms,
                    funding_rate=rate,
                    funding_interval_hours=None,
                )
            )

        rows.extend(page_rows)
        next_cursor = page_rows[-1].funding_time_ms + 1
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor

    return rows


def _fetch_paginated_metric_endpoint(
    http: HttpTransport,
    *,
    url: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    cursor_ms = start_ms

    while cursor_ms <= end_ms:
        resp = http.send(
            HttpRequest(
                method="GET",
                url=url,
                params={
                    "symbol": symbol,
                    "period": "5m",
                    "startTime": str(cursor_ms),
                    "endTime": str(end_ms),
                    "limit": "500",
                },
            )
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise DataValidationError(f"Expected JSON list from {url}")
        if not payload:
            break

        page_dicts: list[dict[str, Any]] = []
        for entry in payload:
            if not isinstance(entry, dict) or "timestamp" not in entry:
                raise DataValidationError(f"Malformed derivative metric entry from {url}")
            page_dicts.append(entry)

        records.extend(page_dicts)
        next_cursor = int(page_dicts[-1]["timestamp"]) + 1
        if next_cursor <= cursor_ms:
            break
        cursor_ms = next_cursor

    return records


def _index_metric_entries(
    entries: list[dict[str, Any]],
    *,
    symbol: str,
    source: str,
    value_keys: tuple[str, ...],
    min_ms: int,
    max_ms: int,
) -> dict[int, tuple[float, ...]]:
    indexed: dict[int, tuple[float, ...]] = {}
    prev_ts: int | None = None
    for entry in entries:
        ts = int(entry["timestamp"])
        if prev_ts is not None:
            if ts == prev_ts:
                raise DataValidationError(
                    f"{symbol} {source}: duplicate metric observation time {ts}"
                )
            if ts < prev_ts:
                raise DataValidationError(
                    f"{symbol} {source}: backward metric observation time {ts} after {prev_ts}"
                )
        prev_ts = ts
        if not (min_ms <= ts <= max_ms):
            continue
        parsed_vals = tuple(
            math.nan
            if entry.get(key) is None
            else _parse_float_optional(str(entry[key]), field_name=key, source=source)
            for key in value_keys
        )
        indexed[ts] = parsed_vals
    return indexed


def fetch_rest_metrics_5m(
    http: HttpTransport,
    endpoints: DataEndpoints,
    *,
    symbol: str,
    start_ms: int,
    end_ms: int,
    include_start: bool = False,
) -> list[RawMetricRow]:
    """Fetch and align all 5 public Binance USD-M 5-minute derivative metric REST endpoints.

    Covers `[start_ms, end_ms]` when `include_start=True`, else `(start_ms, end_ms]`,
    preserving any missing endpoint fields as explicit NaN.
    """
    query_start_ms = start_ms if include_start else start_ms + 1
    if query_start_ms > end_ms:
        return []

    oi_entries = _fetch_paginated_metric_endpoint(
        http,
        url=f"{endpoints.rest_base_url}/futures/data/openInterestHist",
        symbol=symbol,
        start_ms=query_start_ms,
        end_ms=end_ms,
    )
    top_acc_entries = _fetch_paginated_metric_endpoint(
        http,
        url=f"{endpoints.rest_base_url}/futures/data/topLongShortAccountRatio",
        symbol=symbol,
        start_ms=query_start_ms,
        end_ms=end_ms,
    )
    top_pos_entries = _fetch_paginated_metric_endpoint(
        http,
        url=f"{endpoints.rest_base_url}/futures/data/topLongShortPositionRatio",
        symbol=symbol,
        start_ms=query_start_ms,
        end_ms=end_ms,
    )
    global_acc_entries = _fetch_paginated_metric_endpoint(
        http,
        url=f"{endpoints.rest_base_url}/futures/data/globalLongShortAccountRatio",
        symbol=symbol,
        start_ms=query_start_ms,
        end_ms=end_ms,
    )
    taker_entries = _fetch_paginated_metric_endpoint(
        http,
        url=f"{endpoints.rest_base_url}/futures/data/takerlongshortRatio",
        symbol=symbol,
        start_ms=query_start_ms,
        end_ms=end_ms,
    )

    oi_map = _index_metric_entries(
        oi_entries,
        symbol=symbol,
        source="rest:openInterestHist",
        value_keys=("sumOpenInterest", "sumOpenInterestValue"),
        min_ms=query_start_ms,
        max_ms=end_ms,
    )
    top_acc_map = _index_metric_entries(
        top_acc_entries,
        symbol=symbol,
        source="rest:topLongShortAccountRatio",
        value_keys=("longShortRatio",),
        min_ms=query_start_ms,
        max_ms=end_ms,
    )
    top_pos_map = _index_metric_entries(
        top_pos_entries,
        symbol=symbol,
        source="rest:topLongShortPositionRatio",
        value_keys=("longShortRatio",),
        min_ms=query_start_ms,
        max_ms=end_ms,
    )
    global_acc_map = _index_metric_entries(
        global_acc_entries,
        symbol=symbol,
        source="rest:globalLongShortAccountRatio",
        value_keys=("longShortRatio",),
        min_ms=query_start_ms,
        max_ms=end_ms,
    )
    taker_map = _index_metric_entries(
        taker_entries,
        symbol=symbol,
        source="rest:takerlongshortRatio",
        value_keys=("buySellRatio",),
        min_ms=query_start_ms,
        max_ms=end_ms,
    )

    all_times = sorted(
        set(oi_map) | set(top_acc_map) | set(top_pos_map) | set(global_acc_map) | set(taker_map)
    )
    merged: list[RawMetricRow] = []
    for ts in all_times:
        oi_pair = oi_map.get(ts, (math.nan, math.nan))
        merged.append(
            RawMetricRow(
                metric_time_ms=ts,
                open_interest=oi_pair[0],
                open_interest_value=oi_pair[1],
                top_trader_account_ls_ratio=top_acc_map.get(ts, (math.nan,))[0],
                top_trader_position_ls_ratio=top_pos_map.get(ts, (math.nan,))[0],
                global_account_ls_ratio=global_acc_map.get(ts, (math.nan,))[0],
                taker_buy_sell_vol_ratio=taker_map.get(ts, (math.nan,))[0],
            )
        )
    return merged


@dataclass(frozen=True, slots=True)
class BookTickerSnapshot:
    """Public Binance USD-M best bid/offer (BBO) snapshot from `/fapi/v1/ticker/bookTicker`."""

    symbol: str
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    time_ms: int


@dataclass(frozen=True, slots=True)
class PremiumIndexSnapshot:
    """Public Binance USD-M mark price and funding snapshot from `/fapi/v1/premiumIndex`."""

    symbol: str
    mark_price: float
    index_price: float
    last_funding_rate: float
    next_funding_time_ms: int
    time_ms: int


def fetch_exchange_time_ms(
    http: HttpTransport,
    endpoints: DataEndpoints | None = None,
) -> int:
    """Fetch public Binance USD-M server time in UTC milliseconds from `/fapi/v1/time`."""
    resolved = endpoints if endpoints is not None else DataEndpoints()
    url = f"{resolved.rest_base_url}/fapi/v1/time"
    resp = http.send(HttpRequest(method="GET", url=url))
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict) or "serverTime" not in payload:
        raise DataValidationError("Malformed /fapi/v1/time payload: missing serverTime")
    return _parse_int_required(
        str(payload["serverTime"]), field_name="serverTime", source="rest:time"
    )


def fetch_book_tickers(
    http: HttpTransport,
    endpoints: DataEndpoints | None = None,
    *,
    symbols: Sequence[str] | None = None,
) -> dict[str, BookTickerSnapshot]:
    """Fetch live public BBO quotes from `/fapi/v1/ticker/bookTicker` (zero auth)."""
    resolved = endpoints if endpoints is not None else DataEndpoints()
    url = f"{resolved.rest_base_url}/fapi/v1/ticker/bookTicker"
    allowed = (
        frozenset(sym.strip().upper() for sym in symbols if sym.strip())
        if symbols is not None
        else None
    )
    params: dict[str, str] = {}
    if allowed is not None and len(allowed) == 1:
        params["symbol"] = next(iter(allowed))

    resp = http.send(HttpRequest(method="GET", url=url, params=params))
    resp.raise_for_status()
    payload = resp.json()
    entries: list[Any]
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = [payload]
    else:
        raise DataValidationError("Malformed /fapi/v1/ticker/bookTicker payload")

    out: dict[str, BookTickerSnapshot] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol", "")).strip().upper()
        if not sym or (allowed is not None and sym not in allowed):
            continue
        bid_px = _parse_float_required(
            str(item.get("bidPrice", "")), field_name="bidPrice", source=f"rest:bookTicker/{sym}"
        )
        ask_px = _parse_float_required(
            str(item.get("askPrice", "")), field_name="askPrice", source=f"rest:bookTicker/{sym}"
        )
        if bid_px <= 0.0 or ask_px <= 0.0 or ask_px < bid_px:
            raise DataValidationError(
                f"Invalid BBO quote for {sym}: bid={bid_px!r}, ask={ask_px!r}"
            )
        out[sym] = BookTickerSnapshot(
            symbol=sym,
            bid_price=bid_px,
            bid_qty=float(item.get("bidQty", 0.0)),
            ask_price=ask_px,
            ask_qty=float(item.get("askQty", 0.0)),
            time_ms=int(item.get("time", 0)),
        )
    return out


def fetch_premium_index(
    http: HttpTransport,
    endpoints: DataEndpoints | None = None,
    *,
    symbols: Sequence[str] | None = None,
) -> dict[str, PremiumIndexSnapshot]:
    """Fetch public mark price and Funding Settlement rate snapshot from `/fapi/v1/premiumIndex`."""
    resolved = endpoints if endpoints is not None else DataEndpoints()
    url = f"{resolved.rest_base_url}/fapi/v1/premiumIndex"
    allowed = (
        frozenset(sym.strip().upper() for sym in symbols if sym.strip())
        if symbols is not None
        else None
    )
    params: dict[str, str] = {}
    if allowed is not None and len(allowed) == 1:
        params["symbol"] = next(iter(allowed))

    resp = http.send(HttpRequest(method="GET", url=url, params=params))
    resp.raise_for_status()
    payload = resp.json()
    entries: list[Any]
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = [payload]
    else:
        raise DataValidationError("Malformed /fapi/v1/premiumIndex payload")

    out: dict[str, PremiumIndexSnapshot] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol", "")).strip().upper()
        if not sym or (allowed is not None and sym not in allowed):
            continue
        mark_px = _parse_float_required(
            str(item.get("markPrice", "")),
            field_name="markPrice",
            source=f"rest:premiumIndex/{sym}",
        )
        index_px = _parse_float_required(
            str(item.get("indexPrice", "")),
            field_name="indexPrice",
            source=f"rest:premiumIndex/{sym}",
        )
        if mark_px <= 0.0 or index_px <= 0.0:
            raise DataValidationError(
                f"Invalid mark/index price for {sym}: mark={mark_px!r}, index={index_px!r}"
            )
        rate = _parse_float_required(
            str(item.get("lastFundingRate", "0.0")),
            field_name="lastFundingRate",
            source=f"rest:premiumIndex/{sym}",
        )
        out[sym] = PremiumIndexSnapshot(
            symbol=sym,
            mark_price=mark_px,
            index_price=index_px,
            last_funding_rate=rate,
            next_funding_time_ms=int(item.get("nextFundingTime", 0)),
            time_ms=int(item.get("time", 0)),
        )
    return out
