"""End-to-end behavior tests for Binance USD-M data sync and validated Parquet store.

Tests inject only at the pre-agreed outer seams (`HttpTransport` and `Clock`) and
exercise real PyArrow Parquet files in temporary directories.
"""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data import (
    ArchiveChecksumError,
    DataSyncConfig,
    DataValidationError,
    ParquetMarketStore,
    sync_usdm_data,
)
from alphagpt_binance.runtime import HttpRequest, HttpResponse, InMemoryHttpTransport, ManualClock

HOUR_MS = 3_600_000
FIVE_MIN_MS = 300_000


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def _make_zip_bytes(csv_name: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, csv_text.encode("utf-8"))
    return buf.getvalue()


def _make_checksum_bytes(zip_bytes: bytes, zip_name: str) -> bytes:
    digest = hashlib.sha256(zip_bytes).hexdigest()
    return f"{digest}  {zip_name}\n".encode()


def _kline_csv_rows(
    start_ms: int,
    hours: int,
    *,
    base_price: float,
    step_price: float = 1.0,
    with_header: bool = False,
    zero_volume: bool = False,
    premium_mode: bool = False,
) -> str:
    lines: list[str] = []
    if with_header:
        lines.append(
            "open_time,open,high,low,close,volume,close_time,quote_volume,"
            "count,taker_buy_volume,taker_buy_quote_volume,ignore"
        )
    for idx in range(hours):
        open_ms = start_ms + idx * HOUR_MS
        close_ms = open_ms + HOUR_MS - 1
        if premium_mode:
            open_px = base_price + idx * step_price
            close_px = open_px + 0.0001
            high_px = max(open_px, close_px) + 0.0002
            low_px = min(open_px, close_px) - 0.0002
        else:
            open_px = base_price + idx * step_price
            close_px = open_px + 0.5
            high_px = close_px + 1.0
            low_px = open_px - 0.5
        if zero_volume:
            vol = "0"
            qvol = "0"
            cnt = "0"
            tb_vol = "0"
            tb_qvol = "0"
        else:
            vol = f"{10.0 + idx:.4f}"
            qvol = f"{(10.0 + idx) * close_px:.4f}"
            cnt = str(100 + idx)
            tb_vol = f"{5.0 + 0.5 * idx:.4f}"
            tb_qvol = f"{(5.0 + 0.5 * idx) * close_px:.4f}"
        lines.append(
            f"{open_ms},{open_px:.6f},{high_px:.6f},{low_px:.6f},{close_px:.6f},"
            f"{vol},{close_ms},{qvol},{cnt},{tb_vol},{tb_qvol},0"
        )
    return "\n".join(lines) + "\n"


def _funding_csv_rows(
    settlement_times_ms: list[int],
    *,
    rate: float = 0.0001,
    interval_hours: int = 8,
    with_header: bool = True,
) -> str:
    lines: list[str] = []
    if with_header:
        lines.append("calc_time,funding_interval_hours,last_funding_rate")
    for idx, calc_ms in enumerate(settlement_times_ms):
        lines.append(f"{calc_ms},{interval_hours},{rate + idx * 0.00001:.8f}")
    return "\n".join(lines) + "\n"


def _metrics_csv_rows(
    symbol: str,
    metric_times_ms: list[int],
    *,
    oi_base: float = 1000.0,
    with_header: bool = True,
) -> str:
    lines: list[str] = []
    if with_header:
        lines.append(
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio"
        )
    for idx, t_ms in enumerate(metric_times_ms):
        dt = datetime.fromtimestamp(t_ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        oi = oi_base + idx
        oi_val = oi * 100.0
        lines.append(
            f"{dt},{symbol},{oi:.4f},{oi_val:.4f},"
            f"{1.20 + idx * 0.01:.4f},{1.30 + idx * 0.01:.4f},"
            f"{1.10 + idx * 0.01:.4f},{0.95 + idx * 0.005:.4f}"
        )
    return "\n".join(lines) + "\n"


@dataclass
class FakeBinanceUpstream:
    """In-memory fake for Binance Vision S3/archives and Binance USD-M public REST."""

    s3_monthly_symbols: list[str] = field(default_factory=list)
    s3_daily_symbols: list[str] = field(default_factory=list)
    s3_page_size: int = 2
    vision_files: dict[str, bytes] = field(default_factory=dict)
    exchange_info: dict[str, Any] = field(default_factory=lambda: {"symbols": []})
    funding_info: list[dict[str, Any]] = field(default_factory=list)
    leverage_brackets: list[dict[str, Any]] | None = None
    leverage_brackets_status: int = 200
    rest_klines: dict[tuple[str, str], list[list[Any]]] = field(default_factory=dict)
    rest_funding: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rest_metrics: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    rest_page_size: int = 1000

    def add_vision_archive(self, rel_path: str, csv_name: str, csv_text: str) -> None:
        zip_bytes = _make_zip_bytes(csv_name, csv_text)
        zip_name = Path(rel_path).name
        self.vision_files[rel_path] = zip_bytes
        self.vision_files[f"{rel_path}.CHECKSUM"] = _make_checksum_bytes(zip_bytes, zip_name)

    def _filter_rest_window(
        self,
        items: list[Any],
        *,
        time_getter: Any,
        req: HttpRequest,
    ) -> list[Any]:
        start_time = int(req.params["startTime"]) if "startTime" in req.params else None
        end_time = int(req.params["endTime"]) if "endTime" in req.params else None
        limit = min(int(req.params.get("limit", self.rest_page_size)), self.rest_page_size)
        filtered = [
            item
            for item in items
            if (start_time is None or time_getter(item) >= start_time)
            and (end_time is None or time_getter(item) <= end_time)
        ]
        return filtered[:limit]

    def _handle_s3_list(self, req: HttpRequest) -> HttpResponse:
        prefix = req.params.get("prefix", "")
        if "monthly/klines/" in prefix:
            symbols = self.s3_monthly_symbols
        elif "daily/klines/" in prefix:
            symbols = self.s3_daily_symbols
        else:
            symbols = []

        token = req.params.get("continuation-token")
        start_idx = int(token) if token is not None else 0
        page = symbols[start_idx : start_idx + self.s3_page_size]
        next_idx = start_idx + len(page)
        is_truncated = next_idx < len(symbols)

        xml_parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
            f"<IsTruncated>{'true' if is_truncated else 'false'}</IsTruncated>",
        ]
        if is_truncated:
            xml_parts.append(f"<NextContinuationToken>{next_idx}</NextContinuationToken>")
        for sym in page:
            xml_parts.append(f"<CommonPrefixes><Prefix>{prefix}{sym}/</Prefix></CommonPrefixes>")
        xml_parts.append("</ListBucketResult>")
        return HttpResponse(
            status_code=200,
            headers={"content-type": "application/xml"},
            body="".join(xml_parts).encode("utf-8"),
            url=req.url,
        )

    def handler(self, req: HttpRequest) -> HttpResponse:
        if "s3-ap-northeast-1.amazonaws.com/data.binance.vision" in req.url:
            return self._handle_s3_list(req)

        if req.url.startswith("https://data.binance.vision/"):
            rel_path = req.url.removeprefix("https://data.binance.vision/")
            payload = self.vision_files.get(rel_path)
            if payload is None:
                return HttpResponse(status_code=404, headers={}, body=b"Not Found", url=req.url)
            return HttpResponse(status_code=200, headers={}, body=payload, url=req.url)

        if req.url.endswith("/fapi/v1/exchangeInfo"):
            import json

            return HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(self.exchange_info).encode("utf-8"),
                url=req.url,
            )

        if req.url.endswith("/fapi/v1/fundingInfo"):
            import json

            return HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(self.funding_info).encode("utf-8"),
                url=req.url,
            )

        if req.url.endswith("/fapi/v1/leverageBracket"):
            import json

            if self.leverage_brackets_status != 200:
                return HttpResponse(
                    status_code=self.leverage_brackets_status,
                    headers={"content-type": "application/json"},
                    body=b'{"code":-2015,"msg":"Invalid API-key"}',
                    url=req.url,
                )
            if self.leverage_brackets is None:
                return HttpResponse(
                    status_code=401,
                    headers={"content-type": "application/json"},
                    body=b'{"code":-2015,"msg":"Invalid API-key"}',
                    url=req.url,
                )
            return HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(self.leverage_brackets).encode("utf-8"),
                url=req.url,
            )

        rest_kline_endpoints = {
            "/fapi/v1/klines": ("klines", "symbol"),
            "/fapi/v1/markPriceKlines": ("markPriceKlines", "symbol"),
            "/fapi/v1/indexPriceKlines": ("indexPriceKlines", "pair"),
            "/fapi/v1/premiumIndexKlines": ("premiumIndexKlines", "symbol"),
        }
        for suffix, (stream_key, sym_param) in rest_kline_endpoints.items():
            if req.url.endswith(suffix):
                import json

                if sym_param not in req.params:
                    return HttpResponse(
                        status_code=400,
                        headers={"content-type": "application/json"},
                        body=f'{{"code":-1102,"msg":"Missing {sym_param}"}}'.encode(),
                        url=req.url,
                    )
                sym = req.params[sym_param].upper()
                rows = self.rest_klines.get((stream_key, sym), [])
                page = self._filter_rest_window(rows, time_getter=lambda r: int(r[0]), req=req)
                return HttpResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body=json.dumps(page).encode("utf-8"),
                    url=req.url,
                )

        if req.url.endswith("/fapi/v1/fundingRate"):
            import json

            sym = req.params["symbol"].upper()
            funding_rows = self.rest_funding.get(sym, [])
            page = self._filter_rest_window(
                funding_rows, time_getter=lambda r: int(r["fundingTime"]), req=req
            )
            return HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(page).encode("utf-8"),
                url=req.url,
            )

        rest_metric_endpoints = {
            "/futures/data/openInterestHist": "openInterestHist",
            "/futures/data/topLongShortAccountRatio": "topLongShortAccountRatio",
            "/futures/data/topLongShortPositionRatio": "topLongShortPositionRatio",
            "/futures/data/globalLongShortAccountRatio": "globalLongShortAccountRatio",
            "/futures/data/takerlongshortRatio": "takerlongshortRatio",
        }
        for suffix, metric_key in rest_metric_endpoints.items():
            if req.url.endswith(suffix):
                import json

                sym = req.params["symbol"].upper()
                metric_rows = self.rest_metrics.get((metric_key, sym), [])
                page = self._filter_rest_window(
                    metric_rows, time_getter=lambda r: int(r["timestamp"]), req=req
                )
                return HttpResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body=json.dumps(page).encode("utf-8"),
                    url=req.url,
                )

        return HttpResponse(status_code=404, headers={}, body=b"Unknown route", url=req.url)


def _exchange_symbol_entry(
    symbol: str,
    *,
    base_asset: str,
    onboard_ms: int,
    tick_size: str = "0.10",
    step_size: str = "0.001",
    min_qty: str = "0.001",
    min_notional: str = "5",
    maint_margin_pct: str = "2.5000",
    req_margin_pct: str = "5.0000",
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "pair": symbol,
        "contractType": "PERPETUAL",
        "deliveryDate": 4133404800000,
        "onboardDate": onboard_ms,
        "status": "TRADING",
        "maintMarginPercent": maint_margin_pct,
        "requiredMarginPercent": req_margin_pct,
        "baseAsset": base_asset,
        "quoteAsset": "USDT",
        "marginAsset": "USDT",
        "pricePrecision": 2,
        "quantityPrecision": 3,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": tick_size},
            {"filterType": "LOT_SIZE", "stepSize": step_size, "minQty": min_qty},
            {"filterType": "MIN_NOTIONAL", "notional": min_notional},
        ],
    }


def _populate_full_month_archives(
    upstream: FakeBinanceUpstream,
    symbol: str,
    *,
    year: int,
    month: int,
    days: int,
    base_price: float,
    include_metrics: bool = True,
    with_header: bool = False,
) -> None:
    ym = f"{year:04d}-{month:02d}"
    start_ms = _utc_ms(year, month, 1, 0)
    total_hours = days * 24

    upstream.add_vision_archive(
        f"data/futures/um/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip",
        f"{symbol}-1h-{ym}.csv",
        _kline_csv_rows(start_ms, total_hours, base_price=base_price, with_header=with_header),
    )
    upstream.add_vision_archive(
        f"data/futures/um/monthly/markPriceKlines/{symbol}/1h/{symbol}-1h-{ym}.zip",
        f"{symbol}-1h-{ym}.csv",
        _kline_csv_rows(
            start_ms,
            total_hours,
            base_price=base_price + 0.1,
            with_header=with_header,
            zero_volume=True,
        ),
    )
    upstream.add_vision_archive(
        f"data/futures/um/monthly/indexPriceKlines/{symbol}/1h/{symbol}-1h-{ym}.zip",
        f"{symbol}-1h-{ym}.csv",
        _kline_csv_rows(
            start_ms,
            total_hours,
            base_price=base_price - 0.1,
            with_header=with_header,
            zero_volume=True,
        ),
    )
    upstream.add_vision_archive(
        f"data/futures/um/monthly/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{ym}.zip",
        f"{symbol}-1h-{ym}.csv",
        _kline_csv_rows(
            start_ms,
            total_hours,
            base_price=-0.0002,
            step_price=0.00001,
            with_header=with_header,
            zero_volume=True,
            premium_mode=True,
        ),
    )

    settlements = [start_ms + h * HOUR_MS for h in range(0, total_hours, 8)]
    upstream.add_vision_archive(
        f"data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip",
        f"{symbol}-fundingRate-{ym}.csv",
        _funding_csv_rows(settlements, rate=0.0001, interval_hours=8),
    )

    if include_metrics:
        start_dt = datetime(year, month, 1, tzinfo=UTC)
        for day_offset in range(days):
            day_dt = start_dt + timedelta(days=day_offset)
            ymd = day_dt.strftime("%Y-%m-%d")
            day_start_ms = int(day_dt.timestamp() * 1000)
            # 5m metrics from 00:05 to 23:55 plus 24:00 (next midnight) on that day
            times = [day_start_ms + step * FIVE_MIN_MS for step in range(1, 289)]
            upstream.add_vision_archive(
                f"data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{ymd}.zip",
                f"{symbol}-metrics-{ymd}.csv",
                _metrics_csv_rows(symbol, times, oi_base=1000.0 + day_offset * 10.0),
            )


def test_auto_discovers_active_and_delisted_perpetuals_and_syncs_verified_parquet_store(
    tmp_path: Path,
) -> None:
    upstream = FakeBinanceUpstream(
        # Paginated S3 listing includes active BTCUSDT, delisted LUNAUSDT,
        # quarterly delivery BTCUSDT_240628 (must be excluded), and ETHUSDC (non-USDT).
        s3_monthly_symbols=["BTCUSDT", "BTCUSDT_240628", "ETHUSDC", "LUNAUSDT"],
        s3_daily_symbols=["BTCUSDT"],
        s3_page_size=2,
        exchange_info={
            "symbols": [
                _exchange_symbol_entry(
                    "BTCUSDT",
                    base_asset="BTC",
                    onboard_ms=_utc_ms(2019, 9, 8),
                    tick_size="0.10",
                    step_size="0.001",
                    min_qty="0.001",
                    min_notional="5",
                ),
            ]
        },
        funding_info=[{"symbol": "BTCUSDT", "fundingIntervalHours": 8}],
        leverage_brackets=[
            {
                "symbol": "BTCUSDT",
                "brackets": [
                    {
                        "bracket": 1,
                        "initialLeverage": 125,
                        "notionalCap": 50000,
                        "notionalFloor": 0,
                        "maintMarginRatio": 0.004,
                        "cum": 0.0,
                    },
                    {
                        "bracket": 2,
                        "initialLeverage": 100,
                        "notionalCap": 250000,
                        "notionalFloor": 50000,
                        "maintMarginRatio": 0.005,
                        "cum": 50.0,
                    },
                ],
            }
        ],
    )
    # Full month January 2024 (31 days) for both active BTCUSDT and delisted LUNAUSDT.
    _populate_full_month_archives(
        upstream,
        "BTCUSDT",
        year=2024,
        month=1,
        days=31,
        base_price=42000.0,
        include_metrics=True,
        with_header=False,
    )
    _populate_full_month_archives(
        upstream,
        "LUNAUSDT",
        year=2024,
        month=1,
        days=31,
        base_price=0.80,
        include_metrics=False,
        with_header=True,
    )

    transport = InMemoryHttpTransport(upstream.handler)
    clock = ManualClock(datetime(2024, 3, 1, 12, 0, tzinfo=UTC))

    config = DataSyncConfig(
        store_dir=tmp_path / "usdm_store",
        start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        end_utc=datetime(2024, 2, 1, 0, 0, tzinfo=UTC),
    )
    report = sync_usdm_data(config, http=transport, clock=clock)

    assert report.discovered_symbols == ("BTCUSDT", "LUNAUSDT")
    assert report.synced_symbols == ("BTCUSDT", "LUNAUSDT")
    assert report.skipped_symbols == ()

    store = ParquetMarketStore(tmp_path / "usdm_store")
    assert store.list_symbols() == ("BTCUSDT", "LUNAUSDT")

    btc_bars = store.read_bars_1h("BTCUSDT")
    assert len(btc_bars) == 31 * 24
    assert int(btc_bars["open_time_ms"].iloc[0]) == _utc_ms(2024, 1, 1, 0)
    assert int(btc_bars["decision_bar_ms"].iloc[0]) == _utc_ms(2024, 1, 1, 1)
    assert float(btc_bars["open"].iloc[0]) == 42000.0
    assert float(btc_bars["mark_open"].iloc[0]) == 42000.1
    assert float(btc_bars["index_open"].iloc[0]) == 41999.9
    assert float(btc_bars["premium_open"].iloc[0]) == -0.0002
    assert int(btc_bars["metrics_sample_count"].iloc[0]) == 12
    assert float(btc_bars["open_interest"].iloc[0]) == 1011.0

    luna_bars = store.read_bars_1h("LUNAUSDT")
    assert len(luna_bars) == 31 * 24
    assert int(luna_bars["metrics_sample_count"].iloc[0]) == 0
    assert math.isnan(float(luna_bars["open_interest"].iloc[0]))
    assert math.isnan(float(luna_bars["taker_buy_sell_vol_ratio"].iloc[0]))

    btc_funding = store.read_funding_rates("BTCUSDT")
    assert len(btc_funding) == 31 * 3
    assert int(btc_funding["funding_time_ms"].iloc[0]) == _utc_ms(2024, 1, 1, 0)
    assert float(btc_funding["funding_rate"].iloc[0]) == 0.0001

    contracts = store.read_contracts()
    assert set(contracts["symbol"]) == {"BTCUSDT", "LUNAUSDT"}
    btc_spec = contracts.loc[contracts["symbol"] == "BTCUSDT"].iloc[0]
    assert btc_spec["status"] == "TRADING"
    assert float(btc_spec["tick_size"]) == 0.10
    assert float(btc_spec["step_size"]) == 0.001
    assert float(btc_spec["min_notional"]) == 5.0
    luna_spec = contracts.loc[contracts["symbol"] == "LUNAUSDT"].iloc[0]
    assert luna_spec["status"] == "DELISTED"

    brackets = store.read_margin_brackets("BTCUSDT")
    assert len(brackets) == 2
    assert int(brackets["initial_leverage"].iloc[0]) == 125
    assert float(brackets["maint_margin_ratio"].iloc[1]) == 0.005
    assert float(brackets["cum"].iloc[1]) == 50.0


def test_5m_metrics_aggregate_causally_to_1h_decision_bars_with_prefix_invariance(
    tmp_path: Path,
) -> None:
    def _build_upstream(*, future_multiplier: float) -> FakeBinanceUpstream:
        upstream = FakeBinanceUpstream(
            exchange_info={
                "symbols": [
                    _exchange_symbol_entry(
                        "BTCUSDT", base_asset="BTC", onboard_ms=_utc_ms(2020, 1, 1)
                    )
                ]
            }
        )
        start_ms = _utc_ms(2024, 1, 1, 0)
        # Provide daily klines/mark/index/premium for 2024-01-01 (24 bars) + monthly funding.
        upstream.add_vision_archive(
            "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip",
            "BTCUSDT-1h-2024-01-01.csv",
            _kline_csv_rows(start_ms, 24, base_price=42000.0),
        )
        upstream.add_vision_archive(
            "data/futures/um/daily/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip",
            "BTCUSDT-1h-2024-01-01.csv",
            _kline_csv_rows(start_ms, 24, base_price=42000.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            "data/futures/um/daily/indexPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip",
            "BTCUSDT-1h-2024-01-01.csv",
            _kline_csv_rows(start_ms, 24, base_price=42000.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            "data/futures/um/daily/premiumIndexKlines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip",
            "BTCUSDT-1h-2024-01-01.csv",
            _kline_csv_rows(start_ms, 24, base_price=0.0, zero_volume=True, premium_mode=True),
        )
        upstream.add_vision_archive(
            "data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip",
            "BTCUSDT-fundingRate-2024-01.csv",
            _funding_csv_rows(
                [_utc_ms(2024, 1, 1, 0), _utc_ms(2024, 1, 1, 8), _utc_ms(2024, 1, 1, 16)]
            ),
        )

        # Day 1 metrics archive: starts at 00:00:00 (must NOT leak into [00:00, 01:00))
        # and ends at 23:55:00.
        day1_lines = [
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio",
            # Belongs to previous Decision Bar (2024-01-01 00:00:00), NOT bar 0 [00:00, 01:00)
            "2024-01-01 00:00:00,BTCUSDT,9999.0,999900.0,9.0,9.0,9.0,9.0",
            # Two snapshots inside (00:00, 01:00]: 00:30 and exact close 01:00
            "2024-01-01 00:30:00,BTCUSDT,2000.0,200000.0,1.10,1.20,1.05,1.00",
            "2024-01-01 01:00:00,BTCUSDT,2012.0,201200.0,1.15,1.25,1.08,1.50",
            # Strictly after 01:00:00 -> must land in bar 1 [01:00, 02:00) only
            f"2024-01-01 01:05:00,BTCUSDT,{3000.0 * future_multiplier:.2f},"
            f"{300000.0 * future_multiplier:.2f},1.40,1.50,1.30,{2.0 * future_multiplier:.2f}",
            # Observation in final hour [23:00, 24:00)
            f"2024-01-01 23:55:00,BTCUSDT,{4000.0 * future_multiplier:.2f},"
            f"{400000.0 * future_multiplier:.2f},1.60,1.70,1.50,1.10",
        ]
        upstream.add_vision_archive(
            "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip",
            "BTCUSDT-metrics-2024-01-01.csv",
            "\n".join(day1_lines) + "\n",
        )

        # Day 2 metrics archive: 2024-01-02 00:00:00 closes bar 23 [23:00, 24:00),
        # while 2024-01-02 00:05:00 is strictly future and must be excluded.
        day2_lines = [
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio",
            f"2024-01-02 00:00:00,BTCUSDT,{5555.0 * future_multiplier:.2f},"
            f"{555500.0 * future_multiplier:.2f},1.80,1.90,1.75,1.30",
            "2024-01-02 00:05:00,BTCUSDT,8888.0,888800.0,8.0,8.0,8.0,8.0",
        ]
        upstream.add_vision_archive(
            "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-02.zip",
            "BTCUSDT-metrics-2024-01-02.csv",
            "\n".join(day2_lines) + "\n",
        )
        return upstream

    clock = ManualClock(datetime(2024, 2, 10, 0, 0, tzinfo=UTC))
    base_store_dir = tmp_path / "store_base"
    mutated_store_dir = tmp_path / "store_mutated"

    sync_usdm_data(
        DataSyncConfig(
            store_dir=base_store_dir,
            start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            end_utc=datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(_build_upstream(future_multiplier=1.0).handler),
        clock=clock,
    )
    sync_usdm_data(
        DataSyncConfig(
            store_dir=mutated_store_dir,
            start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            end_utc=datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(_build_upstream(future_multiplier=50.0).handler),
        clock=clock,
    )

    base_bars = ParquetMarketStore(base_store_dir).read_bars_1h("BTCUSDT")
    mutated_bars = ParquetMarketStore(mutated_store_dir).read_bars_1h("BTCUSDT")

    # Bar 0 [00:00, 01:00): strictly uses 00:30 and 01:00; immune to 00:00 and >= 01:05 mutations.
    assert int(base_bars["metrics_sample_count"].iloc[0]) == 2
    assert float(base_bars["open_interest"].iloc[0]) == 2012.0
    assert float(base_bars["taker_buy_sell_vol_ratio"].iloc[0]) == 1.25
    assert float(mutated_bars["open_interest"].iloc[0]) == 2012.0
    assert float(mutated_bars["taker_buy_sell_vol_ratio"].iloc[0]) == 1.25

    # Bar 1 [01:00, 02:00): picks up 01:05 only.
    assert int(base_bars["metrics_sample_count"].iloc[1]) == 1
    assert float(base_bars["open_interest"].iloc[1]) == 3000.0
    assert float(mutated_bars["open_interest"].iloc[1]) == 150000.0

    # Bar 23 [23:00, 24:00): picks up 23:55 and boundary close 2024-01-02 00:00:00, NOT 00:05:00.
    assert int(base_bars["metrics_sample_count"].iloc[23]) == 2
    assert float(base_bars["open_interest"].iloc[23]) == 5555.0
    assert float(base_bars["taker_buy_sell_vol_ratio"].iloc[23]) == pytest.approx(1.20, abs=1e-12)


def test_missing_or_partial_derivative_metrics_remain_nan_and_never_zero_fill(
    tmp_path: Path,
) -> None:
    upstream = FakeBinanceUpstream(
        exchange_info={
            "symbols": [
                _exchange_symbol_entry("ETHUSDT", base_asset="ETH", onboard_ms=_utc_ms(2020, 1, 1))
            ]
        }
    )
    for day in (1, 2):
        ymd = f"2024-01-0{day}"
        day_start = _utc_ms(2024, 1, day, 0)
        upstream.add_vision_archive(
            f"data/futures/um/daily/klines/ETHUSDT/1h/ETHUSDT-1h-{ymd}.zip",
            f"ETHUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=2200.0),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/markPriceKlines/ETHUSDT/1h/ETHUSDT-1h-{ymd}.zip",
            f"ETHUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=2200.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/indexPriceKlines/ETHUSDT/1h/ETHUSDT-1h-{ymd}.zip",
            f"ETHUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=2200.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/premiumIndexKlines/ETHUSDT/1h/ETHUSDT-1h-{ymd}.zip",
            f"ETHUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=0.0, zero_volume=True, premium_mode=True),
        )

    settlements = [
        _utc_ms(2024, 1, 1, 0),
        _utc_ms(2024, 1, 1, 8),
        _utc_ms(2024, 1, 1, 16),
        _utc_ms(2024, 1, 2, 0),
        _utc_ms(2024, 1, 2, 8),
        _utc_ms(2024, 1, 2, 16),
    ]
    upstream.add_vision_archive(
        "data/futures/um/monthly/fundingRate/ETHUSDT/ETHUSDT-fundingRate-2024-01.zip",
        "ETHUSDT-fundingRate-2024-01.csv",
        _funding_csv_rows(settlements),
    )

    # Day 1 has NO metrics archive (404). Day 2 has partial fields (blanks in two ratio columns).
    partial_metrics_csv = "\n".join(
        [
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio",
            "2024-01-02 00:30:00,ETHUSDT,500.0,1100000.0,1.25,,1.10,",
        ]
    )
    upstream.add_vision_archive(
        "data/futures/um/daily/metrics/ETHUSDT/ETHUSDT-metrics-2024-01-02.zip",
        "ETHUSDT-metrics-2024-01-02.csv",
        partial_metrics_csv + "\n",
    )

    clock = ManualClock(datetime(2024, 2, 10, 0, 0, tzinfo=UTC))
    sync_usdm_data(
        DataSyncConfig(
            store_dir=tmp_path / "store",
            start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            end_utc=datetime(2024, 1, 3, 0, 0, tzinfo=UTC),
            symbols=("ETHUSDT",),
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )

    bars = ParquetMarketStore(tmp_path / "store").read_bars_1h("ETHUSDT")
    assert len(bars) == 48

    # Day 1 bars: completely missing metrics -> all 6 columns NaN, sample count 0.
    metric_cols = (
        "open_interest",
        "open_interest_value",
        "top_trader_account_ls_ratio",
        "top_trader_position_ls_ratio",
        "global_account_ls_ratio",
        "taker_buy_sell_vol_ratio",
    )
    for col in metric_cols:
        assert bars[col].iloc[:24].isna().all(), f"Expected NaN on Day 1 for {col}"
    assert (bars["metrics_sample_count"].iloc[:24] == 0).all()

    # Day 2 bar 0 (iloc[24]): populated columns exact, blank columns remain NaN (never 0.0).
    assert int(bars["metrics_sample_count"].iloc[24]) == 1
    assert float(bars["open_interest"].iloc[24]) == 500.0
    assert float(bars["top_trader_account_ls_ratio"].iloc[24]) == 1.25
    assert math.isnan(float(bars["top_trader_position_ls_ratio"].iloc[24]))
    assert math.isnan(float(bars["taker_buy_sell_vol_ratio"].iloc[24]))


def _rest_kline_rows(
    start_ms: int,
    hours: int,
    *,
    base_price: float,
    zero_volume: bool = False,
    premium_mode: bool = False,
) -> list[list[Any]]:
    out: list[list[Any]] = []
    for idx in range(hours):
        open_ms = start_ms + idx * HOUR_MS
        close_ms = open_ms + HOUR_MS - 1
        if premium_mode:
            open_px = base_price + idx * 0.00001
            close_px = open_px + 0.00005
            high_px = max(open_px, close_px) + 0.0001
            low_px = min(open_px, close_px) - 0.0001
        else:
            open_px = base_price + idx
            close_px = open_px + 0.5
            high_px = close_px + 1.0
            low_px = open_px - 0.5
        vol = "0" if zero_volume else f"{20.0 + idx:.4f}"
        qvol = "0" if zero_volume else f"{(20.0 + idx) * close_px:.4f}"
        cnt = 0 if zero_volume else 200 + idx
        tb_vol = "0" if zero_volume else f"{10.0 + 0.5 * idx:.4f}"
        tb_qvol = "0" if zero_volume else f"{(10.0 + 0.5 * idx) * close_px:.4f}"
        out.append(
            [
                open_ms,
                f"{open_px:.6f}",
                f"{high_px:.6f}",
                f"{low_px:.6f}",
                f"{close_px:.6f}",
                vol,
                close_ms,
                qvol,
                cnt,
                tb_vol,
                tb_qvol,
                "0",
            ]
        )
    return out


def _build_recent_hybrid_upstream(*, rest_page_size: int = 24) -> FakeBinanceUpstream:
    upstream = FakeBinanceUpstream(
        s3_monthly_symbols=["BTCUSDT"],
        s3_daily_symbols=["BTCUSDT"],
        exchange_info={
            "symbols": [
                _exchange_symbol_entry(
                    "BTCUSDT",
                    base_asset="BTC",
                    onboard_ms=_utc_ms(2019, 9, 8),
                    maint_margin_pct="2.5000",
                    req_margin_pct="5.0000",
                )
            ]
        },
        funding_info=[{"symbol": "BTCUSDT", "fundingIntervalHours": 8}],
        # Simulate unauthenticated mainnet 401 on /fapi/v1/leverageBracket -> exchangeInfo fallback
        leverage_brackets=None,
        leverage_brackets_status=401,
        rest_page_size=rest_page_size,
    )

    # Archive coverage: 2025-12-30, 2025-12-31, and 2026-01-01..2026-01-03 (daily archives).
    archive_days = [
        datetime(2025, 12, 30, tzinfo=UTC),
        datetime(2025, 12, 31, tzinfo=UTC),
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 2, tzinfo=UTC),
        datetime(2026, 1, 3, tzinfo=UTC),
    ]
    for day_idx, day_dt in enumerate(archive_days):
        ymd = day_dt.strftime("%Y-%m-%d")
        day_start = int(day_dt.timestamp() * 1000)
        base_px = 90000.0 + day_idx * 100.0
        upstream.add_vision_archive(
            f"data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-{ymd}.zip",
            f"BTCUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=base_px),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-{ymd}.zip",
            f"BTCUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=base_px + 1.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/indexPriceKlines/BTCUSDT/1h/BTCUSDT-1h-{ymd}.zip",
            f"BTCUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=base_px - 1.0, zero_volume=True),
        )
        upstream.add_vision_archive(
            f"data/futures/um/daily/premiumIndexKlines/BTCUSDT/1h/BTCUSDT-1h-{ymd}.zip",
            f"BTCUSDT-1h-{ymd}.csv",
            _kline_csv_rows(day_start, 24, base_price=0.0001, zero_volume=True, premium_mode=True),
        )
        metric_times = [day_start + step * FIVE_MIN_MS for step in range(1, 289)]
        upstream.add_vision_archive(
            f"data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{ymd}.zip",
            f"BTCUSDT-metrics-{ymd}.csv",
            _metrics_csv_rows("BTCUSDT", metric_times, oi_base=5000.0 + day_idx * 50.0),
        )

    # Monthly fundingRate archive exists for 2025-12 only; 2026-01 must come from REST.
    dec_settlements = [
        _utc_ms(2025, 12, 30, 0),
        _utc_ms(2025, 12, 30, 8),
        _utc_ms(2025, 12, 30, 16),
        _utc_ms(2025, 12, 31, 0),
        _utc_ms(2025, 12, 31, 8),
        _utc_ms(2025, 12, 31, 16),
    ]
    upstream.add_vision_archive(
        "data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-12.zip",
        "BTCUSDT-fundingRate-2025-12.csv",
        _funding_csv_rows(dec_settlements, rate=0.0001, interval_hours=8),
    )

    # Unpublished recent gap: 2026-01-04 00:00 through 2026-01-05 12:00 (36 closed hours)
    # plus an unclosed 12:00 bar that REST endTime filtering excludes.
    rest_start_ms = _utc_ms(2026, 1, 4, 0)
    rest_hours = 37  # 36 closed bars + 1 unclosed bar at 2026-01-05 12:00
    upstream.rest_klines[("klines", "BTCUSDT")] = _rest_kline_rows(
        rest_start_ms, rest_hours, base_price=95000.0
    )
    upstream.rest_klines[("markPriceKlines", "BTCUSDT")] = _rest_kline_rows(
        rest_start_ms, rest_hours, base_price=95001.0, zero_volume=True
    )
    upstream.rest_klines[("indexPriceKlines", "BTCUSDT")] = _rest_kline_rows(
        rest_start_ms, rest_hours, base_price=94999.0, zero_volume=True
    )
    upstream.rest_klines[("premiumIndexKlines", "BTCUSDT")] = _rest_kline_rows(
        rest_start_ms, rest_hours, base_price=-0.0001, zero_volume=True, premium_mode=True
    )

    # REST funding covers 2026-01-01 00:00 through 2026-01-05 08:00 (with slight ms jitter!).
    jan_funding_start = _utc_ms(2026, 1, 1, 0)
    jan_funding_rows: list[dict[str, Any]] = []
    for idx in range(14):  # 4 days * 3 + 2 settlements on Jan 5 (00:00, 08:00)
        ft_ms = jan_funding_start + idx * 8 * HOUR_MS + (2 if idx % 2 == 1 else 0)
        jan_funding_rows.append(
            {
                "symbol": "BTCUSDT",
                "fundingTime": ft_ms,
                "fundingRate": f"{0.00015 + idx * 0.00001:.8f}",
                "markPrice": "95000.0",
            }
        )
    upstream.rest_funding["BTCUSDT"] = jan_funding_rows

    # REST 5m metrics cover (2026-01-04 00:00, 2026-01-05 12:00] (plus future 12:05).
    rest_metric_times = [rest_start_ms + step * FIVE_MIN_MS for step in range(1, 36 * 12 + 2)]
    upstream.rest_metrics[("openInterestHist", "BTCUSDT")] = [
        {
            "symbol": "BTCUSDT",
            "sumOpenInterest": f"{7000.0 + idx:.4f}",
            "sumOpenInterestValue": f"{(7000.0 + idx) * 95000.0:.4f}",
            "timestamp": t_ms,
        }
        for idx, t_ms in enumerate(rest_metric_times)
    ]
    upstream.rest_metrics[("topLongShortAccountRatio", "BTCUSDT")] = [
        {"symbol": "BTCUSDT", "longShortRatio": f"{1.40 + idx * 0.001:.4f}", "timestamp": t_ms}
        for idx, t_ms in enumerate(rest_metric_times)
    ]
    upstream.rest_metrics[("topLongShortPositionRatio", "BTCUSDT")] = [
        {"symbol": "BTCUSDT", "longShortRatio": f"{1.50 + idx * 0.001:.4f}", "timestamp": t_ms}
        for idx, t_ms in enumerate(rest_metric_times)
    ]
    upstream.rest_metrics[("globalLongShortAccountRatio", "BTCUSDT")] = [
        {"symbol": "BTCUSDT", "longShortRatio": f"{1.20 + idx * 0.001:.4f}", "timestamp": t_ms}
        for idx, t_ms in enumerate(rest_metric_times)
    ]
    upstream.rest_metrics[("takerlongshortRatio", "BTCUSDT")] = [
        {"buySellRatio": f"{1.05 + (idx % 4) * 0.05:.4f}", "timestamp": t_ms}
        for idx, t_ms in enumerate(rest_metric_times)
    ]
    return upstream


def test_recent_30_day_archive_gap_fills_seamlessly_via_public_rest_and_margin_fallback(
    tmp_path: Path,
) -> None:
    upstream = _build_recent_hybrid_upstream(rest_page_size=24)
    transport = InMemoryHttpTransport(upstream.handler)
    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))

    report = sync_usdm_data(
        DataSyncConfig(
            store_dir=tmp_path / "store",
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=transport,
        clock=clock,
    )

    assert report.synced_symbols == ("BTCUSDT",)
    store = ParquetMarketStore(tmp_path / "store")
    bars = store.read_bars_1h("BTCUSDT")

    # 5 full archive days (120h) + 36 REST closed hours = 156 bars ending at Decision Bar 12:00Z.
    assert len(bars) == 156
    assert int(bars["open_time_ms"].iloc[0]) == _utc_ms(2025, 12, 30, 0)
    assert int(bars["decision_bar_ms"].iloc[-1]) == _utc_ms(2026, 1, 5, 12)
    assert float(bars["open"].iloc[120]) == 95000.0
    assert int(bars["metrics_sample_count"].iloc[120]) == 12
    assert float(bars["open_interest"].iloc[120]) == 7011.0
    # Final closed bar [11:00, 12:00) must include 12:00:00 metric (idx 431 -> 7431.0), NOT 12:05.
    assert int(bars["metrics_sample_count"].iloc[-1]) == 12
    assert float(bars["open_interest"].iloc[-1]) == 7431.0

    # Verify funding spans Dec 30 00:00 through Jan 5 08:00 seamlessly (20 settlements).
    funding = store.read_funding_rates("BTCUSDT")
    assert len(funding) == 20
    assert int(funding["funding_time_ms"].iloc[0]) == _utc_ms(2025, 12, 30, 0)
    assert int(funding["funding_time_ms"].iloc[-1]) == _utc_ms(2026, 1, 5, 8)

    # Verify /fapi/v1/leverageBracket 401 fell back cleanly to exchangeInfo margin bracket.
    brackets = store.read_margin_brackets("BTCUSDT")
    assert len(brackets) == 1
    assert brackets["bracket_source"].iloc[0] == "exchange_info_fallback"
    assert int(brackets["initial_leverage"].iloc[0]) == 20
    assert float(brackets["maint_margin_ratio"].iloc[0]) == 0.025


def test_incremental_sync_advances_committed_store_without_redownloading_prior_months(
    tmp_path: Path,
) -> None:
    upstream = _build_recent_hybrid_upstream(rest_page_size=24)
    store_dir = tmp_path / "store"

    # Initial sync at 2026-01-05 06:30Z -> latest closed Decision Bar is 06:00Z (150 bars).
    clock = ManualClock(datetime(2026, 1, 5, 6, 30, tzinfo=UTC))
    t1 = InMemoryHttpTransport(upstream.handler)
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=t1,
        clock=clock,
    )
    store = ParquetMarketStore(store_dir)
    assert len(store.read_bars_1h("BTCUSDT")) == 150
    assert store.latest_decision_bar_ms("BTCUSDT") == _utc_ms(2026, 1, 5, 6)

    # Advance clock to 12:34Z and run incremental sync with start_utc=None.
    clock.set_time(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    t2 = InMemoryHttpTransport(upstream.handler)
    inc_report = sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=None,
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=t2,
        clock=clock,
    )

    assert inc_report.symbol_reports[0].bars_written == 6
    assert len(store.read_bars_1h("BTCUSDT")) == 156
    assert store.latest_decision_bar_ms("BTCUSDT") == _utc_ms(2026, 1, 5, 12)
    assert len(store.read_funding_rates("BTCUSDT")) == 20

    # Prior committed month (2025-12) must not be re-downloaded during incremental catch-up.
    requested_urls = [req.url for req in t2.recorded_requests]
    assert not any("2025-12" in url for url in requested_urls)


def _snapshot_directory_hashes(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


def _seed_committed_store(store_dir: Path) -> tuple[FakeBinanceUpstream, dict[str, str]]:
    """Commit a valid initial 2026-01-01..2026-01-05 06:00 store and return its file hash map."""
    upstream = _build_recent_hybrid_upstream(rest_page_size=24)
    clock = ManualClock(datetime(2026, 1, 5, 6, 30, tzinfo=UTC))
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )
    return upstream, _snapshot_directory_hashes(store_dir)


def test_rejects_archive_checksum_mismatch_and_missing_checksum_without_polluting_store(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    upstream, before_hashes = _seed_committed_store(store_dir)

    # Corrupt checksum of a Vision archive and attempt a forced re-sync.
    corrupt_key = "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01-01.zip.CHECKSUM"
    upstream.vision_files[corrupt_key] = b"0" * 64 + b"  BTCUSDT-1h-2026-01-01.zip\n"
    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    with pytest.raises(ArchiveChecksumError, match="SHA256 verification failed"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                end_utc=None,
                symbols=("BTCUSDT",),
                force=True,
            ),
            http=InMemoryHttpTransport(upstream.handler),
            clock=clock,
        )
    assert _snapshot_directory_hashes(store_dir) == before_hashes

    # Remove .CHECKSUM entirely -> must also reject without touching committed store.
    del upstream.vision_files[corrupt_key]
    with pytest.raises(ArchiveChecksumError, match="Missing SHA256 checksum"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                end_utc=None,
                symbols=("BTCUSDT",),
                force=True,
            ),
            http=InMemoryHttpTransport(upstream.handler),
            clock=clock,
        )
    assert _snapshot_directory_hashes(store_dir) == before_hashes


@pytest.mark.parametrize(
    ("corruption_kind", "expected_pattern"),
    [
        ("duplicate_bar", "duplicate bar open time"),
        ("backward_bar", "backward bar open time"),
        ("gap_bar", "gap between bar open times"),
        ("non_positive_price", "non-positive OHLC price"),
        ("inverted_ohlc", "inconsistent OHLC bounds"),
        ("negative_volume", "negative or non-finite volume"),
        ("taker_exceeds_volume", "taker_buy_volume exceeds volume"),
        ("mark_mismatch", "markPriceKlines bar open times do not match"),
        ("funding_gap", "Funding Settlement"),
    ],
)
def test_rejects_corrupt_bars_ohlcv_and_funding_gaps_without_polluting_store(
    tmp_path: Path,
    corruption_kind: str,
    expected_pattern: str,
) -> None:
    store_dir = tmp_path / "store"
    _upstream, before_hashes = _seed_committed_store(store_dir)

    bad = _build_recent_hybrid_upstream(rest_page_size=24)
    jan1_start = _utc_ms(2026, 1, 1, 0)
    kline_path = "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01-01.zip"
    mark_path = "data/futures/um/daily/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2026-01-01.zip"
    csv_name = "BTCUSDT-1h-2026-01-01.csv"

    base_lines = _kline_csv_rows(jan1_start, 24, base_price=90200.0).strip().splitlines()

    if corruption_kind == "duplicate_bar":
        base_lines.insert(3, base_lines[2])
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "backward_bar":
        base_lines[3], base_lines[4] = base_lines[4], base_lines[3]
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "gap_bar":
        # Remove hour 5 on 2025-12-30 (outside the 30-day window when clock is in Feb 2026).
        del base_lines[5]
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
        # Run with clock 45 days later so REST cannot paper over an old archive gap.
        late_clock = ManualClock(datetime(2026, 2, 20, 0, 0, tzinfo=UTC))
        with pytest.raises(DataValidationError, match=expected_pattern):
            sync_usdm_data(
                DataSyncConfig(
                    store_dir=store_dir,
                    start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                    end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
                    symbols=("BTCUSDT",),
                    force=True,
                ),
                http=InMemoryHttpTransport(bad.handler),
                clock=late_clock,
            )
        assert _snapshot_directory_hashes(store_dir) == before_hashes
        return
    elif corruption_kind == "non_positive_price":
        cols = base_lines[2].split(",")
        cols[4] = "0.000000"
        cols[3] = "0.000000"
        base_lines[2] = ",".join(cols)
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "inverted_ohlc":
        cols = base_lines[2].split(",")
        cols[2], cols[3] = cols[3], cols[2]
        base_lines[2] = ",".join(cols)
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "negative_volume":
        cols = base_lines[2].split(",")
        cols[5] = "-1.0"
        base_lines[2] = ",".join(cols)
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "taker_exceeds_volume":
        cols = base_lines[2].split(",")
        cols[9] = "999999.0"
        base_lines[2] = ",".join(cols)
        bad.add_vision_archive(kline_path, csv_name, "\n".join(base_lines) + "\n")
    elif corruption_kind == "mark_mismatch":
        mark_lines = (
            _kline_csv_rows(jan1_start, 24, base_price=90201.0, zero_volume=True)
            .strip()
            .splitlines()
        )
        # Drop the final hour from markPriceKlines in an older window (no REST fill).
        del mark_lines[-1]
        bad.add_vision_archive(mark_path, csv_name, "\n".join(mark_lines) + "\n")
        late_clock = ManualClock(datetime(2026, 2, 20, 0, 0, tzinfo=UTC))
        with pytest.raises(DataValidationError, match=expected_pattern):
            sync_usdm_data(
                DataSyncConfig(
                    store_dir=store_dir,
                    start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                    end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
                    symbols=("BTCUSDT",),
                    force=True,
                ),
                http=InMemoryHttpTransport(bad.handler),
                clock=late_clock,
            )
        assert _snapshot_directory_hashes(store_dir) == before_hashes
        return
    elif corruption_kind == "funding_gap":
        # Remove the 2026-01-05 08:00 settlement from REST funding during incremental sync.
        bad.rest_funding["BTCUSDT"] = [
            row
            for row in bad.rest_funding["BTCUSDT"]
            if int(row["fundingTime"]) < _utc_ms(2026, 1, 5, 8)
        ]

    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    with pytest.raises(DataValidationError, match=expected_pattern):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                end_utc=None,
                symbols=("BTCUSDT",),
                force=(corruption_kind != "funding_gap"),
            ),
            http=InMemoryHttpTransport(bad.handler),
            clock=clock,
        )

    assert _snapshot_directory_hashes(store_dir) == before_hashes


def test_rejects_unclosed_bar_from_rest_or_archive_without_polluting_store(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    upstream, before_hashes = _seed_committed_store(store_dir)

    # Misbehaving REST transport ignores endTime and returns the unclosed 12:00 bar at 12:34Z.
    def _unclosed_rest_handler(req: HttpRequest) -> HttpResponse:
        if req.url.endswith("/fapi/v1/klines"):
            import json

            rows = upstream.rest_klines[("klines", "BTCUSDT")]
            start_t = int(req.params["startTime"])
            unfiltered = [r for r in rows if int(r[0]) >= start_t]
            return HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(unfiltered).encode("utf-8"),
                url=req.url,
            )
        return upstream.handler(req)

    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    with pytest.raises(DataValidationError, match="unclosed bar"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=None,
                end_utc=None,
                symbols=("BTCUSDT",),
            ),
            http=InMemoryHttpTransport(_unclosed_rest_handler),
            clock=clock,
        )
    assert _snapshot_directory_hashes(store_dir) == before_hashes

    # Unclosed bar embedded in a Vision archive when clock is mid-month must also be rejected.
    bad_archive_upstream = _build_recent_hybrid_upstream()
    # Set clock to 2026-01-01 12:30Z while daily archive 2026-01-01 contains all 24h (up to 23:00).
    midday_clock = ManualClock(datetime(2026, 1, 1, 12, 30, tzinfo=UTC))
    # Provide an explicit monthly archive for 2026-01 containing bars after 12:00Z.
    jan1_start = _utc_ms(2026, 1, 1, 0)
    bad_archive_upstream.add_vision_archive(
        "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01-01.zip",
        "BTCUSDT-1h-2026-01-01.csv",
        _kline_csv_rows(jan1_start, 24, base_price=90000.0),
    )
    # Use a 2025-12-31 archive with an injected unclosed 2026-01-01 12:00 bar!
    dec31_start = _utc_ms(2025, 12, 31, 0)
    dec31_plus_unclosed = _kline_csv_rows(dec31_start, 24, base_price=90000.0) + _kline_csv_rows(
        _utc_ms(2026, 1, 1, 12), 1, base_price=90500.0
    )
    bad_archive_upstream.add_vision_archive(
        "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2025-12-31.zip",
        "BTCUSDT-1h-2025-12-31.csv",
        dec31_plus_unclosed,
    )
    with pytest.raises(DataValidationError, match="unclosed bar"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2025, 12, 31, 0, 0, tzinfo=UTC),
                end_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                symbols=("BTCUSDT",),
                force=True,
            ),
            http=InMemoryHttpTransport(bad_archive_upstream.handler),
            clock=midday_clock,
        )
    assert _snapshot_directory_hashes(store_dir) == before_hashes


def test_multi_symbol_sync_rolls_back_atomically_when_second_symbol_fails(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    upstream, before_hashes = _seed_committed_store(store_dir)

    # Add a second contract ETHUSDT whose checksum is corrupted during a 2-symbol sync.
    upstream.exchange_info["symbols"].append(
        _exchange_symbol_entry("ETHUSDT", base_asset="ETH", onboard_ms=_utc_ms(2020, 1, 1))
    )
    eth_path = "data/futures/um/daily/klines/ETHUSDT/1h/ETHUSDT-1h-2026-01-01.zip"
    upstream.add_vision_archive(
        eth_path,
        "ETHUSDT-1h-2026-01-01.csv",
        _kline_csv_rows(_utc_ms(2026, 1, 1, 0), 24, base_price=3200.0),
    )
    upstream.vision_files[f"{eth_path}.CHECKSUM"] = b"f" * 64 + b"  ETHUSDT-1h-2026-01-01.zip\n"

    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    with pytest.raises(ArchiveChecksumError, match="SHA256 verification failed"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                end_utc=None,
                symbols=("BTCUSDT", "ETHUSDT"),
            ),
            http=InMemoryHttpTransport(upstream.handler),
            clock=clock,
        )

    # Neither BTCUSDT's committed partition nor metadata may be modified when ETHUSDT fails.
    assert _snapshot_directory_hashes(store_dir) == before_hashes


def test_cli_data_sync_end_to_end_via_runtime_context(tmp_path: Path) -> None:
    import json

    upstream = _build_recent_hybrid_upstream(rest_page_size=24)
    store_dir = tmp_path / "cli_store"
    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    ctx = RuntimeContext(clock=clock, http=InMemoryHttpTransport(upstream.handler))

    sync_out = io.StringIO()
    sync_err = io.StringIO()
    sync_exit = run_cli(
        [
            "data",
            "sync",
            "--store",
            str(store_dir),
            "--start",
            "2025-12-30",
            "--end",
            "2026-01-05",
            "--json",
        ],
        context=ctx,
        stdout=sync_out,
        stderr=sync_err,
    )

    assert sync_exit == 0, sync_err.getvalue()
    assert sync_err.getvalue() == ""
    sync_payload = json.loads(sync_out.getvalue())
    assert sync_payload["synced_symbols"] == ["BTCUSDT"]
    assert sync_payload["symbol_reports"][0]["bars_written"] == 156
    assert sync_payload["end_utc"] == "2026-01-05T12:00:00Z"

    store = ParquetMarketStore(store_dir)
    assert store.list_symbols() == ("BTCUSDT",)
    assert store.latest_decision_bar_ms("BTCUSDT") == _utc_ms(2026, 1, 5, 12)
    assert len(store.read_bars_1h("BTCUSDT")) == 156

    # Human-readable text output also succeeds cleanly on incremental up-to-date run.
    text_out = io.StringIO()
    text_err = io.StringIO()
    assert (
        run_cli(
            ["data", "sync", "--store", str(store_dir), "--symbols", "BTCUSDT"],
            context=ctx,
            stdout=text_out,
            stderr=text_err,
        )
        == 0
    )
    assert "0/1 contracts" in text_out.getvalue()


def test_incremental_sync_exact_boundary_preserves_prior_bars_and_rejects_disjoint_gap(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "store"
    upstream, before_hashes = _seed_committed_store(store_dir)
    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))

    # Passing --start strictly after committed Decision Bar (06:00) must be rejected without
    # modifying any committed partition.
    with pytest.raises(DataValidationError, match="leaves a gap after committed Decision Bar"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=store_dir,
                start_utc=datetime(2026, 1, 5, 8, 0, tzinfo=UTC),
                end_utc=None,
                symbols=("BTCUSDT",),
            ),
            http=InMemoryHttpTransport(upstream.handler),
            clock=clock,
        )
    assert _snapshot_directory_hashes(store_dir) == before_hashes

    # Passing --start equal to committed Decision Bar (06:00) must merge incrementally
    # without wiping 2026-01-01..2026-01-05 05:00!
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=datetime(2026, 1, 5, 6, 0, tzinfo=UTC),
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )
    store = ParquetMarketStore(store_dir)
    bars = store.read_bars_1h("BTCUSDT")
    assert len(bars) == 156
    assert int(bars["open_time_ms"].iloc[0]) == _utc_ms(2025, 12, 30, 0)
    assert int(bars["decision_bar_ms"].iloc[-1]) == _utc_ms(2026, 1, 5, 12)


def test_funding_jitter_exact_midday_boundary_and_interval_transition(tmp_path: Path) -> None:
    # 1. Incremental sync where REST re-emits the boundary 00:00 settlement with +2ms jitter.
    store_dir = tmp_path / "jitter_store"
    upstream, _ = _seed_committed_store(store_dir)
    # Inject +2ms jitter on Jan 5 00:00 (already committed snapped to 00:00:00.000).
    for row in upstream.rest_funding["BTCUSDT"]:
        if int(row["fundingTime"]) == _utc_ms(2026, 1, 5, 0):
            row["fundingTime"] = _utc_ms(2026, 1, 5, 0) + 2

    clock = ManualClock(datetime(2026, 1, 5, 8, 30, tzinfo=UTC))
    # Sync through exact mid-day settlement boundary 2026-01-05 08:00:00Z.
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=None,
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )
    funding = ParquetMarketStore(store_dir).read_funding_rates("BTCUSDT")
    assert int(funding["funding_time_ms"].iloc[-1]) == _utc_ms(2026, 1, 5, 8)

    # 2. Missing settlement at exact mid-day Decision Bar 08:00 must be rejected.
    midday_store = tmp_path / "midday_gap"
    missing_08 = _build_recent_hybrid_upstream()
    missing_08.rest_funding["BTCUSDT"] = [
        r
        for r in missing_08.rest_funding["BTCUSDT"]
        if int(r["fundingTime"]) < _utc_ms(2026, 1, 5, 8)
    ]
    with pytest.raises(DataValidationError, match="missing trailing Funding Settlement"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=midday_store,
                start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
                end_utc=datetime(2026, 1, 5, 8, 0, tzinfo=UTC),
                symbols=("BTCUSDT",),
            ),
            http=InMemoryHttpTransport(missing_08.handler),
            clock=clock,
        )

    # 3. Legitimate 8h -> 4h REST interval transition succeeds, while missing 4h settlement fails.
    transition = _build_recent_hybrid_upstream()
    transition.funding_info = [{"symbol": "BTCUSDT", "fundingIntervalHours": 4}]
    # Jan 1..Jan 2 stay 8h, then switch to 4h starting Jan 3 00:00 through Jan 5 08:00.
    trans_rows: list[dict[str, Any]] = []
    for day in (1, 2):
        for hr in (0, 8, 16):
            trans_rows.append(
                {
                    "symbol": "BTCUSDT",
                    "fundingTime": _utc_ms(2026, 1, day, hr),
                    "fundingRate": "0.0001",
                }
            )
    for day in (3, 4):
        for hr in (0, 4, 8, 12, 16, 20):
            trans_rows.append(
                {
                    "symbol": "BTCUSDT",
                    "fundingTime": _utc_ms(2026, 1, day, hr),
                    "fundingRate": "0.0001",
                }
            )
    for hr in (0, 4, 8):
        trans_rows.append(
            {
                "symbol": "BTCUSDT",
                "fundingTime": _utc_ms(2026, 1, 5, hr),
                "fundingRate": "0.0001",
            }
        )
    transition.rest_funding["BTCUSDT"] = trans_rows

    sync_usdm_data(
        DataSyncConfig(
            store_dir=tmp_path / "transition_ok",
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=datetime(2026, 1, 5, 8, 0, tzinfo=UTC),
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(transition.handler),
        clock=clock,
    )
    trans_df = ParquetMarketStore(tmp_path / "transition_ok").read_funding_rates("BTCUSDT")
    assert int(trans_df["funding_interval_hours"].iloc[-1]) == 4

    # Dropping Jan 5 04:00 (creating an 8h gap after switching to 4h) must fail validation.
    transition.rest_funding["BTCUSDT"] = [
        r for r in trans_rows if int(r["fundingTime"]) != _utc_ms(2026, 1, 5, 4)
    ]
    with pytest.raises(DataValidationError, match="Funding Settlement coverage gap"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=tmp_path / "transition_gap",
                start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
                end_utc=datetime(2026, 1, 5, 8, 0, tzinfo=UTC),
                symbols=("BTCUSDT",),
            ),
            http=InMemoryHttpTransport(transition.handler),
            clock=clock,
        )


def test_metrics_vision_to_rest_boundary_preserves_midnight_and_respects_30d_limit(
    tmp_path: Path,
) -> None:
    upstream = _build_recent_hybrid_upstream()
    # Replace 2026-01-03 Vision metrics archive so it ends at 23:55 (no 2026-01-04 00:00:00).
    day3_start = _utc_ms(2026, 1, 3, 0)
    day3_times = [day3_start + idx * FIVE_MIN_MS for idx in range(1, 288)]  # 00:05 .. 23:55
    upstream.add_vision_archive(
        "data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-01-03.zip",
        "BTCUSDT-metrics-2026-01-03.csv",
        _metrics_csv_rows("BTCUSDT", day3_times, oi_base=6000.0),
    )
    # Add exact 2026-01-04 00:00:00 closing snapshot into REST metrics with sentinel OI 6999.0.
    midnight_ms = _utc_ms(2026, 1, 4, 0)
    upstream.rest_metrics[("openInterestHist", "BTCUSDT")].insert(
        0,
        {
            "symbol": "BTCUSDT",
            "sumOpenInterest": "6999.0000",
            "sumOpenInterestValue": "699900000.0000",
            "timestamp": midnight_ms,
        },
    )
    for key in (
        "topLongShortAccountRatio",
        "topLongShortPositionRatio",
        "globalLongShortAccountRatio",
    ):
        upstream.rest_metrics[(key, "BTCUSDT")].insert(
            0, {"symbol": "BTCUSDT", "longShortRatio": "1.5000", "timestamp": midnight_ms}
        )
    upstream.rest_metrics[("takerlongshortRatio", "BTCUSDT")].insert(
        0, {"buySellRatio": "1.2500", "timestamp": midnight_ms}
    )

    clock = ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    transport = InMemoryHttpTransport(upstream.handler)
    sync_usdm_data(
        DataSyncConfig(
            store_dir=tmp_path / "store",
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=transport,
        clock=clock,
    )

    bars = ParquetMarketStore(tmp_path / "store").read_bars_1h("BTCUSDT")
    # Bar 119 is 2026-01-03 [23:00, 24:00): must receive 2026-01-04 00:00:00 from REST!
    bar_23 = bars.loc[bars["open_time_ms"] == _utc_ms(2026, 1, 3, 23)].iloc[0]
    assert int(bar_23["metrics_sample_count"]) == 12
    assert float(bar_23["open_interest"]) == 6999.0

    # Verify every /futures/data/* REST request respects Binance's 30-day lookback ceiling.
    min_allowed_ms = clock.now_ms() - 30 * 86_400_000
    for req in transport.recorded_requests:
        if "/futures/data/" in req.url and "startTime" in req.params:
            assert int(req.params["startTime"]) >= min_allowed_ms


def test_versioned_metadata_http400_bracket_fallback_delisted_brackets_and_leading_gap(
    tmp_path: Path,
) -> None:
    # 1. HTTP 400 on /fapi/v1/leverageBracket falls back to exchangeInfo; delisted gets default.
    upstream = _build_recent_hybrid_upstream()
    upstream.leverage_brackets_status = 400
    upstream.s3_monthly_symbols = ["BTCUSDT", "OLDUSDT"]
    _populate_full_month_archives(
        upstream,
        "OLDUSDT",
        year=2025,
        month=12,
        days=31,
        base_price=1.0,
        include_metrics=False,
    )
    store_dir = tmp_path / "versioned_store"
    clock = ManualClock(datetime(2026, 1, 5, 6, 30, tzinfo=UTC))
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
            end_utc=None,
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )
    store = ParquetMarketStore(store_dir)
    old_brackets = store.read_margin_brackets("OLDUSDT")
    assert len(old_brackets) == 1
    assert old_brackets["bracket_source"].iloc[0] == "delisted_default"
    btc_brackets = store.read_margin_brackets("BTCUSDT")
    assert btc_brackets["bracket_source"].iloc[0] == "exchange_info_fallback"

    # 2. Updating tickSize on a later sync appends a new contract metadata version rather than
    # overwriting historical versions.
    clock.set_time(datetime(2026, 1, 5, 12, 34, tzinfo=UTC))
    upstream.exchange_info["symbols"][0]["filters"][0]["tickSize"] = "0.50"
    sync_usdm_data(
        DataSyncConfig(
            store_dir=store_dir,
            start_utc=None,
            end_utc=None,
            symbols=("BTCUSDT",),
        ),
        http=InMemoryHttpTransport(upstream.handler),
        clock=clock,
    )
    all_versions = store.read_contracts(latest_only=False)
    btc_versions = all_versions.loc[all_versions["symbol"] == "BTCUSDT"]
    assert len(btc_versions) == 2
    assert list(btc_versions["tick_size"]) == [0.10, 0.50]
    latest_contracts = store.read_contracts(latest_only=True)
    btc_latest = latest_contracts.loc[latest_contracts["symbol"] == "BTCUSDT"].iloc[0]
    assert float(btc_latest["tick_size"]) == 0.50

    # 3. Active TRADING contract with missing leading archive after onboardDate must be rejected.
    gap_upstream = _build_recent_hybrid_upstream()
    for dataset in ("klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines"):
        del gap_upstream.vision_files[
            f"data/futures/um/daily/{dataset}/BTCUSDT/1h/BTCUSDT-1h-2025-12-30.zip"
        ]
    late_clock = ManualClock(datetime(2026, 2, 15, 0, 0, tzinfo=UTC))
    with pytest.raises(DataValidationError, match="leading gap for active TRADING contract"):
        sync_usdm_data(
            DataSyncConfig(
                store_dir=tmp_path / "leading_gap",
                start_utc=datetime(2025, 12, 30, 0, 0, tzinfo=UTC),
                end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
                symbols=("BTCUSDT",),
            ),
            http=InMemoryHttpTransport(gap_upstream.handler),
            clock=late_clock,
        )


def test_cli_data_sync_returns_nonzero_and_preserves_store_on_checksum_failure(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "cli_store"
    upstream, before_hashes = _seed_committed_store(store_dir)

    bad_key = "data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01-01.zip.CHECKSUM"
    upstream.vision_files[bad_key] = b"a" * 64 + b"  BTCUSDT-1h-2026-01-01.zip\n"

    ctx = RuntimeContext(
        clock=ManualClock(datetime(2026, 1, 5, 12, 34, tzinfo=UTC)),
        http=InMemoryHttpTransport(upstream.handler),
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            "data",
            "sync",
            "--store",
            str(store_dir),
            "--start",
            "2026-01-01",
            "--symbols",
            "BTCUSDT",
            "--force",
        ],
        context=ctx,
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 1
    assert "SHA256 verification failed" in stderr.getvalue()
    assert _snapshot_directory_hashes(store_dir) == before_hashes
