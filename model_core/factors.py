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
