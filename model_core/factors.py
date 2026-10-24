import numpy as np
import pandas as pd

from .config import FEATURE_NAMES


def compute_features(frame):
    close = frame["close"]
    returns = close.pct_change(fill_method=None)
    volatility = returns.rolling(180, min_periods=180).std().clip(lower=1e-5)
    columns = [close.pct_change(window, fill_method=None) / (volatility * np.sqrt(window)) for window in (6, 24, 72, 180)]
    columns.extend((close / close.rolling(window).mean() - 1) / (volatility * np.sqrt(window)) for window in (24, 72, 180))
    columns.append(-columns[0])
    volume_ratio = frame["volume"] / frame["volume"].rolling(180).mean()
    columns.append(returns / volatility * volume_ratio.clip(0, 3))
    columns.append((2 * frame["taker_base"] / frame["volume"].replace(0, np.nan) - 1).rolling(6).mean())
    result = pd.concat(columns, axis=1)
    result.columns = FEATURE_NAMES
    return result.replace([np.inf, -np.inf], np.nan).clip(-5, 5)


def compute_daily_features(frame):
    result = compute_features(frame)
    log_return = np.log(frame["close"] / frame["close"].shift(1))
    volatility = log_return.shift(1).rolling(180).std().clip(lower=1e-5)
    result["reversal_4h"] = -log_return / volatility
    result["reversal_12h"] = -log_return.rolling(3).sum() / (np.sqrt(3) * volatility)
    total_volume = frame["volume"].rolling(6).sum().replace(0, np.nan)
    result["taker_imbalance_1d"] = 2 * frame["taker_base"].rolling(6).sum() / total_volume - 1
    seasonal_volume = frame["quote_volume"].groupby(frame.index.hour).transform(lambda values: values.shift(1).rolling(30).mean())
    result["relative_volume_4h"] = np.log(frame["quote_volume"].replace(0, np.nan) / seasonal_volume.replace(0, np.nan))
    result["volume_return_interaction"] = log_return / volatility * result["relative_volume_4h"].clip(-2, 2)
    result["range_1d"] = np.sqrt(np.log(frame["high"] / frame["low"]).pow(2).rolling(6).mean()) / volatility
    squares = log_return.pow(2).rolling(24).sum()
    result["downside_share_4d"] = log_return.clip(upper=0).pow(2).rolling(24).sum().div(squares.where(squares != 0)).where(squares != 0, 0.5)
    return result.replace([np.inf, -np.inf], np.nan).clip(-5, 5)
