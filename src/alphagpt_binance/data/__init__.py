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

__all__ = [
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
    "SymbolSyncReport",
    "SymbolSyncStatus",
    "discover_usdm_perpetual_symbols",
    "sync_usdm_data",
]
