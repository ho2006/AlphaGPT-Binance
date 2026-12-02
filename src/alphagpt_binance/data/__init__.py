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
from alphagpt_binance.data.sources import (
    BookTickerSnapshot,
    PremiumIndexSnapshot,
    discover_usdm_perpetual_symbols,
    fetch_book_tickers,
    fetch_premium_index,
)
from alphagpt_binance.data.store import ParquetMarketStore
from alphagpt_binance.data.sync import sync_usdm_data
from alphagpt_binance.data.universe import (
    DEFAULT_INDEX_BASE_ASSETS,
    DEFAULT_STABLECOIN_BASE_ASSETS,
    ContractExclusionReason,
    RebalanceFrequency,
    UniverseConfig,
    UniverseEvent,
    UniverseEventAction,
    UniverseEventReason,
    UniverseResult,
    UniverseSnapshot,
    UniverseSummary,
    build_dynamic_universe,
    build_dynamic_universe_from_bars,
    export_universe_result,
)

__all__ = [
    "DEFAULT_INDEX_BASE_ASSETS",
    "DEFAULT_STABLECOIN_BASE_ASSETS",
    "ArchiveChecksumError",
    "BookTickerSnapshot",
    "ContractExclusionReason",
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
    "PremiumIndexSnapshot",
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
    "build_dynamic_universe_from_bars",
    "discover_usdm_perpetual_symbols",
    "export_universe_result",
    "fetch_book_tickers",
    "fetch_premium_index",
    "sync_usdm_data",
]
