import argparse
import json
from pathlib import Path

import pandas as pd

from model_core.config import DATA_DIR, INTERVAL_MS, SYMBOLS
from .fetcher import fetch_klines, request_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    server_ms = int(request_json("/api/v3/time")["serverTime"])
    start = int(pd.Timestamp(args.start, tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp(args.end, tz="UTC").timestamp() * 1000) if args.end else server_ms
    end = min(end, server_ms) // INTERVAL_MS * INTERVAL_MS
    if start % INTERVAL_MS:
        raise ValueError("Start must align with a UTC 4h boundary")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    downloaded = {}
    for symbol in SYMBOLS:
        downloaded[symbol] = fetch_klines(symbol, start, end)
        print(f"{symbol}: {len(downloaded[symbol])} closed candles", flush=True)
    for symbol, rows in downloaded.items():
        destination = args.data_dir / f"{symbol}_4h.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(rows), encoding="utf-8")
        temporary.replace(destination)


if __name__ == "__main__":
    main()
