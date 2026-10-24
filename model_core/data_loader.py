import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_DIR, FEATURE_NAMES, INTERVAL_MS, SYMBOLS
from .factors import compute_daily_features, compute_features


def validate_rows(rows, symbol, closed_before_ms):
    columns = ("time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore")
    frame = pd.DataFrame(rows, columns=columns).apply(pd.to_numeric, errors="raise")
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Empty or nonfinite data: {symbol}")
    if frame["time"].duplicated().any() or not frame["time"].is_monotonic_increasing:
        raise ValueError(f"Duplicate or unsorted candles: {symbol}")
    if not (frame["time"].diff().dropna() == INTERVAL_MS).all() or (frame["time"] % INTERVAL_MS != 0).any():
        raise ValueError(f"Missing or misaligned 4h candles: {symbol}")
    if ((frame["close_time"] < frame["time"]) | (frame["close_time"] >= frame["time"] + INTERVAL_MS) | (frame["time"] + INTERVAL_MS > closed_before_ms)).any():
        raise ValueError(f"Unclosed or invalid candle timestamps: {symbol}")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"Nonpositive prices: {symbol}")
    if ((frame["high"] < frame[["open", "close"]].max(axis=1)) | (frame["low"] > frame[["open", "close"]].min(axis=1))).any():
        raise ValueError(f"Invalid OHLC: {symbol}")
    if (frame[["volume", "quote_volume", "taker_base", "taker_quote", "trades"]] < 0).any().any() or (frame["taker_base"] > frame["volume"]).any():
        raise ValueError(f"Invalid volume: {symbol}")
    frame.index = pd.to_datetime(frame["time"], unit="ms", utc=True)
    return frame


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    features: np.ndarray
    returns: np.ndarray
    opens: np.ndarray
    indices: np.ndarray
    hashes: dict
    raw_rows: int
    closes: np.ndarray
    feature_names: tuple = FEATURE_NAMES


def load_data(directory=DATA_DIR, daily_features=False):
    frames = []
    hashes = {}
    cutoff = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    for symbol in SYMBOLS:
        path = directory / f"{symbol}_4h.json"
        content = path.read_bytes()
        hashes[symbol] = hashlib.sha256(content).hexdigest()
        frames.append(validate_rows(json.loads(content), symbol, cutoff))
    if not all(frame.index.equals(frames[0].index) for frame in frames):
        raise ValueError("Symbols must have identical timestamps")
    builder = compute_daily_features if daily_features else compute_features
    computed = [builder(frame) for frame in frames]
    features = np.stack([frame.to_numpy() for frame in computed], axis=1)
    opens = np.stack([frame["open"].to_numpy() for frame in frames], axis=1)
    closes = np.stack([frame["close"].to_numpy() for frame in frames], axis=1)
    valid = np.isfinite(features).all(axis=(1, 2))
    valid[-2:] = False
    indices = np.flatnonzero(valid)
    if len(indices) < 1000 or not np.all(np.diff(indices) == 1):
        raise ValueError("Insufficient or discontinuous feature history")
    returns = opens[indices + 2] / opens[indices + 1] - 1
    return MarketData(frames[0].index[indices], features[indices], returns, opens, indices, hashes, len(frames[0]), closes[indices], tuple(computed[0].columns))
