"""Binance USD-M market data sync, validation, and partitioned Parquet store."""

from __future__ import annotations

from alphagpt_binance.data.models import (
    ArchiveChecksumError,
    ContractSpec,
    DataEndpoints,
    DataError,
    DataIntegrityError,
    DataSyncConfig,
    DataSyncReport,
    DataValidationError,
    KlineDataset,
    MarginBracket,
    SymbolSyncReport,
    SymbolSyncStatus,
)
from alphagpt_binance.data.sources import discover_usdm_perpetual_symbols
from alphagpt_binance.data.store import ParquetMarketStore
from alphagpt_binance.data.sync import sync_usdm_data
from alphagpt_binance.data.universe import (
    DEFAULT_INDEX_BASE_ASSETS,
    DEFAULT_STABLECOIN_BASE_ASSETS,
    RebalanceFrequency,
    UniverseConfig,
    UniverseEvent,
    UniverseEventAction,
    UniverseEventReason,
    UniverseResult,
    UniverseSnapshot,
    UniverseSummary,
    build_dynamic_universe,
)

__all__ = [
    "DEFAULT_INDEX_BASE_ASSETS",
    "DEFAULT_STABLECOIN_BASE_ASSETS",
    "ArchiveChecksumError",
    "ContractSpec",
    "DataEndpoints",
    "DataError",
    "DataIntegrityError",
    "DataSyncConfig",
    "DataSyncReport",
    "DataValidationError",
    "KlineDataset",
    "MarginBracket",
    "ParquetMarketStore",
    "RebalanceFrequency",
    "SymbolSyncReport",
    "SymbolSyncStatus",
    "UniverseConfig",
    "UniverseEvent",
    "UniverseEventAction",
    "UniverseEventReason",
    "UniverseResult",
    "UniverseSnapshot",
    "UniverseSummary",
    "build_dynamic_universe",
    "discover_usdm_perpetual_symbols",
    "sync_usdm_data",
]
