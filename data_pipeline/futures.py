import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from model_core.config import INTERVAL_MS, ROOT, SYMBOLS
from model_core.daily import save_json
from model_core.data_loader import validate_rows


def request(path, params=None):
    url = "https://fapi.binance.com" + path + ("?" + urlencode(params) if params else "")
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def candles(symbol, start, end, mark=False):
    rows, cursor = [], start
    while cursor < end:
        page = request("/fapi/v1/markPriceKlines" if mark else "/fapi/v1/klines", {"symbol": symbol, "interval": "4h", "startTime": cursor, "endTime": end - 1, "limit": 1000})
        if not isinstance(page, list) or not page or page[0][0] != cursor:
            raise ValueError(f"Incomplete futures candles: {symbol}, {cursor}")
        rows.extend(page)
        cursor = int(page[-1][0]) + INTERVAL_MS
        time.sleep(0.1)
    frame = validate_rows(rows, symbol, end)
    if int(frame.time.iloc[-1]) + INTERVAL_MS != end:
        raise ValueError("Incomplete futures end boundary")
    return rows


def funding(symbol, start, end):
    rows, cursor = [], start
    while cursor < end:
        page = request("/fapi/v1/fundingRate", {"symbol": symbol, "startTime": cursor, "endTime": end - 1, "limit": 1000})
        if not isinstance(page, list):
            raise ValueError("Invalid funding response")
        if not page:
            break
        if int(page[0]["fundingTime"]) < cursor:
            raise ValueError("Funding pagination failed")
        rows.extend(page)
        cursor = int(page[-1]["fundingTime"]) + 1
        time.sleep(0.1)
    if not rows:
        raise ValueError("Missing funding history")
    return rows


def download(directory, start, end):
    if directory.exists():
        raise FileExistsError("Use a fresh futures data directory")
    server = int(request("/fapi/v1/time")["serverTime"])
    end = min(end, server) // INTERVAL_MS * INTERVAL_MS
    if start % INTERVAL_MS or start >= end:
        raise ValueError("Invalid UTC 4h range")
    directory.mkdir(parents=True)
    metadata = {"market": "binance_usdm", "start_ms": start, "end_ms": end, "complete": False}
    save_json(directory / "manifest.json", metadata)
    for symbol in SYMBOLS:
        for suffix, rows in (("4h", candles(symbol, start, end)), ("mark_4h", candles(symbol, start, end, True)), ("funding", funding(symbol, start, end))):
            save_json(directory / f"{symbol}_{suffix}.json", rows)
        print(f"{symbol}: futures, mark prices and funding saved", flush=True)
    save_json(directory / "exchange_info.json", request("/fapi/v1/exchangeInfo"))
    metadata["complete"] = True
    save_json(directory / "manifest.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    args = parser.parse_args()
    download(args.data_dir, int(pd.Timestamp(args.start, tz="UTC").timestamp() * 1000), int(pd.Timestamp(args.end, tz="UTC").timestamp() * 1000))
