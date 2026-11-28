"""Typed domain models, configuration, and errors for Binance USD-M market data."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from alphagpt_binance.runtime.clock import ensure_utc

HOUR_MS: int = 3_600_000
FIVE_MIN_MS: int = 300_000
DAY_MS: int = 86_400_000
REST_RETENTION_DAYS: int = 30
REST_RETENTION_MS: int = REST_RETENTION_DAYS * DAY_MS
SCHEMA_VERSION: int = 1

DEFAULT_VISION_BASE_URL: str = "https://data.binance.vision"
DEFAULT_VISION_S3_URL: str = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DEFAULT_REST_BASE_URL: str = "https://fapi.binance.com"

KlineDataset = Literal["klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines"]
SymbolSyncStatus = Literal["synced", "up_to_date", "skipped_no_data_in_range"]


class DataError(RuntimeError):
    """Base error for Binance USD-M market data ingestion and storage."""


class DataIntegrityError(DataError):
    """Raised when archive integrity or market data invariants are violated."""


class ArchiveChecksumError(DataIntegrityError):
    """Raised when a Binance Vision archive fails SHA256 or archive verification."""


class DataValidationError(DataIntegrityError):
    """Raised when market bars, derivative metrics, or Funding Settlement rows fail validation."""


@dataclass(frozen=True, slots=True)
class DataEndpoints:
    """Upstream public URLs for Binance Vision archives and Binance USD-M REST."""

    vision_base_url: str = DEFAULT_VISION_BASE_URL
    vision_s3_url: str = DEFAULT_VISION_S3_URL
    rest_base_url: str = DEFAULT_REST_BASE_URL

    def __post_init__(self) -> None:
        object.__setattr__(self, "vision_base_url", self.vision_base_url.rstrip("/"))
        object.__setattr__(self, "vision_s3_url", self.vision_s3_url.rstrip("/"))
        object.__setattr__(self, "rest_base_url", self.rest_base_url.rstrip("/"))


@dataclass(frozen=True, slots=True)
class DataSyncConfig:
    """Configuration for a Binance USD-M historical and incremental data sync run."""

    store_dir: Path
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    symbols: tuple[str, ...] | None = None
    endpoints: DataEndpoints = field(default_factory=DataEndpoints)
    force: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "store_dir", Path(self.store_dir))
        if self.start_utc is not None:
            object.__setattr__(self, "start_utc", ensure_utc(self.start_utc))
        if self.end_utc is not None:
            object.__setattr__(self, "end_utc", ensure_utc(self.end_utc))
        if self.symbols is not None:
            normalized = tuple(
                dict.fromkeys(sym.strip().upper() for sym in self.symbols if sym.strip())
            )
            if not normalized:
                raise ValueError("Explicit contracts cannot be empty")
            object.__setattr__(self, "symbols", normalized)


@dataclass(frozen=True, slots=True)
class ContractSpec:
    """Versioned trading rules and lifecycle metadata for one USD-M contract."""

    symbol: str
    pair: str
    contract_type: str
    status: str
    base_asset: str
    quote_asset: str
    margin_asset: str
    onboard_date_ms: int | None
    delivery_date_ms: int | None
    price_precision: int
    quantity_precision: int
    tick_size: float
    step_size: float
    min_qty: float
    min_notional: float
    maint_margin_percent: float
    required_margin_percent: float
    funding_interval_hours: int
    metadata_source: str
    synced_at_ms: int


@dataclass(frozen=True, slots=True)
class MarginBracket:
    """One tiered maintenance-margin and notional cap bracket for a USD-M contract."""

    symbol: str
    bracket: int
    initial_leverage: int
    notional_floor: float
    notional_cap: float
    maint_margin_ratio: float
    cum: float
    bracket_source: str
    synced_at_ms: int


@dataclass(frozen=True, slots=True)
class SymbolSyncReport:
    """Outcome summary for one contract during a sync run."""

    symbol: str
    status: SymbolSyncStatus
    bars_written: int
    funding_rows_written: int
    first_open_ms: int | None
    last_decision_bar_ms: int | None
    metrics_available_bars: int
    metrics_missing_bars: int


@dataclass(frozen=True, slots=True)
class DataSyncReport:
    """Structured summary emitted after a data sync run completes."""

    store_dir: str
    synced_at_utc: str
    start_utc: str
    end_utc: str
    discovered_symbols: tuple[str, ...]
    synced_symbols: tuple[str, ...]
    skipped_symbols: tuple[str, ...]
    symbol_reports: tuple[SymbolSyncReport, ...]
    contract_metadata_count: int
    margin_bracket_count: int
