import json
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from model_core.config import INTERVAL_MS, SYMBOLS
from model_core.data_loader import validate_rows


BASE_URL = "https://data-api.binance.vision"


def request_json(path, params=None):
    query = "?" + urlencode(params) if params else ""
    with urlopen(BASE_URL + path + query, timeout=30) as response:
        return json.load(response)


def fetch_klines(symbol, start_ms, end_ms, request=request_json):
    if symbol not in SYMBOLS or start_ms >= end_ms:
        raise ValueError("Unsupported symbol or invalid date range")
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        page = request("/api/v3/klines", {"symbol": symbol, "interval": "4h", "startTime": cursor, "endTime": end_ms - 1, "limit": 1000})
        if not isinstance(page, list):
            raise ValueError(f"Unexpected Binance response: {symbol}")
        if not page:
            break
        if page[0][0] < cursor or page[-1][0] < page[0][0]:
            raise ValueError("Binance pagination did not advance")
        rows.extend(row for row in page if row[6] < end_ms)
        cursor = page[-1][0] + INTERVAL_MS
        time.sleep(0.05)
    frame = validate_rows(rows, symbol, end_ms)
    if frame["time"].iloc[0] != start_ms or frame["time"].iloc[-1] + INTERVAL_MS != end_ms:
        raise ValueError(f"Incomplete requested history: {symbol}")
    return rows
