from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
INTERVAL_MS = 14_400_000
DATA_DIR = ROOT / "data" / "binance"
FEATURE_NAMES = (
    "momentum_1d", "momentum_4d", "momentum_12d", "momentum_30d",
    "trend_4d", "trend_12d", "trend_30d", "reversal_1d",
    "volume_pressure", "taker_pressure",
)
