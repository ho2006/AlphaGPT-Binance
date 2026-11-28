"""Partitioned Parquet market data store with atomic commit semantics."""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from alphagpt_binance.data.models import HOUR_MS, ContractSpec, MarginBracket

BARS_1H_SCHEMA: pa.Schema = pa.schema(
    [
        ("symbol", pa.string()),
        ("open_time_ms", pa.int64()),
        ("close_time_ms", pa.int64()),
        ("decision_bar_ms", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("quote_volume", pa.float64()),
        ("trade_count", pa.int64()),
        ("taker_buy_volume", pa.float64()),
        ("taker_buy_quote_volume", pa.float64()),
        ("mark_open", pa.float64()),
        ("mark_high", pa.float64()),
        ("mark_low", pa.float64()),
        ("mark_close", pa.float64()),
        ("index_open", pa.float64()),
        ("index_high", pa.float64()),
        ("index_low", pa.float64()),
        ("index_close", pa.float64()),
        ("premium_open", pa.float64()),
        ("premium_high", pa.float64()),
        ("premium_low", pa.float64()),
        ("premium_close", pa.float64()),
        ("open_interest", pa.float64()),
        ("open_interest_value", pa.float64()),
        ("top_trader_account_ls_ratio", pa.float64()),
        ("top_trader_position_ls_ratio", pa.float64()),
        ("global_account_ls_ratio", pa.float64()),
        ("taker_buy_sell_vol_ratio", pa.float64()),
        ("metrics_sample_count", pa.int32()),
    ]
)

FUNDING_RATES_SCHEMA: pa.Schema = pa.schema(
    [
        ("symbol", pa.string()),
        ("funding_time_ms", pa.int64()),
        ("funding_rate", pa.float64()),
        ("funding_interval_hours", pa.int32()),
    ]
)

CONTRACTS_SCHEMA: pa.Schema = pa.schema(
    [
        ("symbol", pa.string()),
        ("pair", pa.string()),
        ("contract_type", pa.string()),
        ("status", pa.string()),
        ("base_asset", pa.string()),
        ("quote_asset", pa.string()),
        ("margin_asset", pa.string()),
        ("onboard_date_ms", pa.int64()),
        ("delivery_date_ms", pa.int64()),
        ("price_precision", pa.int32()),
        ("quantity_precision", pa.int32()),
        ("tick_size", pa.float64()),
        ("step_size", pa.float64()),
        ("min_qty", pa.float64()),
        ("min_notional", pa.float64()),
        ("maint_margin_percent", pa.float64()),
        ("required_margin_percent", pa.float64()),
        ("funding_interval_hours", pa.int32()),
        ("metadata_source", pa.string()),
        ("synced_at_ms", pa.int64()),
    ]
)

MARGIN_BRACKETS_SCHEMA: pa.Schema = pa.schema(
    [
        ("symbol", pa.string()),
        ("bracket", pa.int32()),
        ("initial_leverage", pa.int32()),
        ("notional_floor", pa.float64()),
        ("notional_cap", pa.float64()),
        ("maint_margin_ratio", pa.float64()),
        ("cum", pa.float64()),
        ("bracket_source", pa.string()),
        ("synced_at_ms", pa.int64()),
    ]
)

_CONTRACT_VALUE_COLS: tuple[str, ...] = tuple(
    field.name for field in CONTRACTS_SCHEMA if field.name != "synced_at_ms"
)
_BRACKET_VALUE_COLS: tuple[str, ...] = tuple(
    field.name for field in MARGIN_BRACKETS_SCHEMA if field.name != "synced_at_ms"
)


def year_month_from_ms(epoch_ms: int) -> str:
    """Format UTC epoch milliseconds as `YYYY-MM` partition key."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=UTC).strftime("%Y-%m")


def write_temp_parquet(frame: pd.DataFrame, target_path: Path, schema: pa.Schema) -> Path:
    """Write a DataFrame to a uniquely named sibling temp Parquet file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{uuid.uuid4().hex}")
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    try:
        pq.write_table(table, tmp_path, compression="zstd")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def write_temp_json(payload: dict[str, Any], target_path: Path) -> Path:
    """Write a JSON object to a uniquely named sibling temp file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{uuid.uuid4().hex}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def commit_pending_files(pending: list[tuple[Path, Path]]) -> None:
    """Atomically promote staged temporary files to their final target paths."""
    for tmp_path, target_path in pending:
        os.replace(tmp_path, target_path)
    pending.clear()


def rollback_pending_files(
    pending: list[tuple[Path, Path]],
    *,
    prune_root: Path | None = None,
) -> None:
    """Delete staged temporary files and optionally prune empty directories below `prune_root`."""
    candidate_dirs: set[Path] = set()
    for tmp_path, _target in pending:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        candidate_dirs.add(tmp_path.parent)
    pending.clear()

    if prune_root is None:
        return

    root_resolved = prune_root.resolve()
    for directory in sorted(candidate_dirs, key=lambda p: len(p.parts), reverse=True):
        cur = directory
        while cur.exists():
            if cur.resolve() == root_resolved:
                break
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent


def _empty_frame(schema: pa.Schema) -> pd.DataFrame:
    return pa.Table.from_pylist([], schema=schema).to_pandas()


def _normalize_compare_value(val: Any) -> Any:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    return val


def _row_signature(row: pd.Series[Any], columns: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(_normalize_compare_value(row[col]) for col in columns)


def _merge_versioned_contracts(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
) -> pd.DataFrame:
    """Append new contract metadata versions only when trading rules or status changed."""
    if existing.empty:
        return incoming.sort_values(["symbol", "synced_at_ms"], kind="mergesort").reset_index(
            drop=True
        )
    if incoming.empty:
        return existing

    latest_existing = (
        existing.sort_values("synced_at_ms", kind="mergesort").groupby("symbol", sort=False).tail(1)
    )
    latest_sigs: dict[str, tuple[Any, ...]] = {
        str(row["symbol"]): _row_signature(row, _CONTRACT_VALUE_COLS)
        for _, row in latest_existing.iterrows()
    }

    changed_indices: list[int] = []
    for idx, row in incoming.iterrows():
        sym = str(row["symbol"])
        sig = _row_signature(row, _CONTRACT_VALUE_COLS)
        if latest_sigs.get(sym) != sig:
            changed_indices.append(int(idx))
            latest_sigs[sym] = sig

    if not changed_indices:
        return existing

    to_append = incoming.iloc[changed_indices]
    return (
        pd.concat([existing, to_append], ignore_index=True)
        .drop_duplicates(subset=["symbol", "synced_at_ms"], keep="last")
        .sort_values(["symbol", "synced_at_ms"], kind="mergesort")
        .reset_index(drop=True)
    )


def _merge_versioned_brackets(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
) -> pd.DataFrame:
    """Append new margin-bracket table snapshots per contract only when tiers changed."""
    if existing.empty:
        return incoming.sort_values(
            ["symbol", "synced_at_ms", "bracket"], kind="mergesort"
        ).reset_index(drop=True)
    if incoming.empty:
        return existing

    latest_sigs: dict[str, tuple[tuple[Any, ...], ...]] = {}
    for sym_obj, sym_df in existing.groupby("symbol", sort=False):
        sym = str(sym_obj)
        max_sync = int(sym_df["synced_at_ms"].max())
        latest_slice = sym_df.loc[sym_df["synced_at_ms"] == max_sync].sort_values(
            "bracket", kind="mergesort"
        )
        latest_sigs[sym] = tuple(
            _row_signature(row, _BRACKET_VALUE_COLS) for _, row in latest_slice.iterrows()
        )

    appended_frames: list[pd.DataFrame] = []
    for sym_obj, sym_df in incoming.groupby("symbol", sort=True):
        sym = str(sym_obj)
        ordered = sym_df.sort_values("bracket", kind="mergesort")
        sig = tuple(_row_signature(row, _BRACKET_VALUE_COLS) for _, row in ordered.iterrows())
        if latest_sigs.get(sym) != sig:
            appended_frames.append(ordered)
            latest_sigs[sym] = sig

    if not appended_frames:
        return existing

    return (
        pd.concat([existing, *appended_frames], ignore_index=True)
        .drop_duplicates(subset=["symbol", "synced_at_ms", "bracket"], keep="last")
        .sort_values(["symbol", "synced_at_ms", "bracket"], kind="mergesort")
        .reset_index(drop=True)
    )


class StoreTransaction:
    """Atomic multi-file pending-write transaction for ParquetMarketStore commits."""

    def __init__(self, store: ParquetMarketStore) -> None:
        self._store = store
        self._pending: list[tuple[Path, Path]] = []
        self._committed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if not self._committed:
            self.rollback()

    def _prepare_monthly_partitions(
        self,
        *,
        frame: pd.DataFrame,
        time_col: str,
        schema: pa.Schema,
        target_for_month: Any,
    ) -> None:
        if frame.empty:
            return
        with_ym = frame.copy()
        with_ym["_ym"] = [year_month_from_ms(int(ms)) for ms in with_ym[time_col]]
        for ym_obj, part_df in with_ym.groupby("_ym", sort=True):
            ym = str(ym_obj)
            clean_df = part_df.drop(columns=["_ym"]).sort_values(time_col, kind="mergesort")
            target: Path = target_for_month(ym)
            tmp = write_temp_parquet(clean_df, target, schema)
            self._pending.append((tmp, target))

    def prepare_symbol_partitions(
        self,
        *,
        symbol: str,
        bars_frame: pd.DataFrame,
        funding_frame: pd.DataFrame,
    ) -> None:
        """Write temp Parquet partitions for one contract's `bars_1h` and `funding_rates`."""
        sym = symbol.upper()
        self._prepare_monthly_partitions(
            frame=bars_frame,
            time_col="open_time_ms",
            schema=BARS_1H_SCHEMA,
            target_for_month=lambda ym: self._store.bars_partition_path(sym, ym),
        )
        self._prepare_monthly_partitions(
            frame=funding_frame,
            time_col="funding_time_ms",
            schema=FUNDING_RATES_SCHEMA,
            target_for_month=lambda ym: self._store.funding_partition_path(sym, ym),
        )

    def prepare_metadata(
        self,
        *,
        contracts: Sequence[ContractSpec],
        brackets: Iterable[MarginBracket],
        manifest: dict[str, Any],
    ) -> None:
        """Write temp versioned contract specs, margin brackets, and sync manifest."""
        existing_contracts = self._store.read_contracts(latest_only=False)
        new_contracts_df = (
            pd.DataFrame([asdict(spec) for spec in contracts])
            if contracts
            else _empty_frame(CONTRACTS_SCHEMA)
        )
        merged_contracts = _merge_versioned_contracts(existing_contracts, new_contracts_df)

        new_brackets_list = [asdict(item) for item in brackets]
        existing_brackets = self._store.read_margin_brackets(latest_only=False)
        new_brackets_df = (
            pd.DataFrame(new_brackets_list)
            if new_brackets_list
            else _empty_frame(MARGIN_BRACKETS_SCHEMA)
        )
        merged_brackets = _merge_versioned_brackets(existing_brackets, new_brackets_df)

        contracts_target = self._store.metadata_dir / "contracts.parquet"
        brackets_target = self._store.metadata_dir / "margin_brackets.parquet"
        manifest_target = self._store.metadata_dir / "sync_manifest.json"
        self._pending.append(
            (
                write_temp_parquet(merged_contracts, contracts_target, CONTRACTS_SCHEMA),
                contracts_target,
            )
        )
        self._pending.append(
            (
                write_temp_parquet(merged_brackets, brackets_target, MARGIN_BRACKETS_SCHEMA),
                brackets_target,
            )
        )
        self._pending.append((write_temp_json(manifest, manifest_target), manifest_target))

    def commit(self) -> None:
        """Atomically promote all pending temporary files to their final paths."""
        commit_pending_files(self._pending)
        self._committed = True

    def rollback(self) -> None:
        """Delete all pending temporary files and prune any empty newly created directories."""
        rollback_pending_files(self._pending, prune_root=self._store.root_dir)


class ParquetMarketStore:
    """Validated, Hive-partitioned Parquet repository for Binance USD-M market data."""

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir)

    @property
    def root_dir(self) -> Path:
        return self._root

    @property
    def bars_dir(self) -> Path:
        return self._root / "bars_1h"

    @property
    def funding_dir(self) -> Path:
        return self._root / "funding_rates"

    @property
    def metadata_dir(self) -> Path:
        return self._root / "metadata"

    def bars_partition_path(self, symbol: str, year_month: str) -> Path:
        return (
            self.bars_dir / f"symbol={symbol.upper()}" / f"year_month={year_month}" / "part.parquet"
        )

    def funding_partition_path(self, symbol: str, year_month: str) -> Path:
        return (
            self.funding_dir
            / f"symbol={symbol.upper()}"
            / f"year_month={year_month}"
            / "part.parquet"
        )

    def list_symbols(self) -> tuple[str, ...]:
        """Return all contracts that have committed `bars_1h` partitions."""
        if not self.bars_dir.exists():
            return ()
        symbols: list[str] = []
        for entry in sorted(self.bars_dir.iterdir()):
            if (
                entry.is_dir()
                and entry.name.startswith("symbol=")
                and any(entry.glob("year_month=*/part.parquet"))
            ):
                symbols.append(entry.name.removeprefix("symbol="))
        return tuple(symbols)

    def _read_symbol_partitions(
        self,
        table_dir: Path,
        symbol: str,
        *,
        schema: pa.Schema,
        sort_col: str,
        columns: Sequence[str] | None = None,
        min_year_month: str | None = None,
        max_year_month: str | None = None,
    ) -> pd.DataFrame:
        if columns is not None:
            selected_names = list(dict.fromkeys([*columns, sort_col]))
            missing = [name for name in selected_names if schema.get_field_index(name) == -1]
            if missing:
                raise ValueError(f"Unknown columns for {table_dir.name}: {missing}")
            effective_schema = pa.schema([schema.field(name) for name in selected_names])
        else:
            selected_names = None
            effective_schema = schema

        sym_dir = table_dir / f"symbol={symbol.upper()}"
        if not sym_dir.exists():
            return _empty_frame(effective_schema)
        part_files = sorted(sym_dir.glob("year_month=*/part.parquet"))
        if min_year_month is not None or max_year_month is not None:
            filtered_files: list[Path] = []
            for path in part_files:
                ym = path.parent.name.removeprefix("year_month=")
                if min_year_month is not None and ym < min_year_month:
                    continue
                if max_year_month is not None and ym > max_year_month:
                    continue
                filtered_files.append(path)
            part_files = filtered_files
        if not part_files:
            return _empty_frame(effective_schema)
        tables = [
            pq.read_table(path, columns=selected_names, schema=effective_schema)
            for path in part_files
        ]
        frame = pa.concat_tables(tables).to_pandas()
        return frame.sort_values(sort_col, kind="mergesort").reset_index(drop=True)

    def read_bars_1h(
        self,
        symbol: str,
        *,
        start_open_ms: int | None = None,
        end_decision_bar_ms: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Read committed 1-hour bars for one contract, sorted ascending by `open_time_ms`."""
        read_cols: list[str] | None = None
        if columns is not None:
            req = list(columns)
            extra: list[str] = []
            if start_open_ms is not None and "open_time_ms" not in req:
                extra.append("open_time_ms")
            if end_decision_bar_ms is not None and "decision_bar_ms" not in req:
                extra.append("decision_bar_ms")
            read_cols = [*req, *extra]

        min_ym = year_month_from_ms(start_open_ms) if start_open_ms is not None else None
        max_ym = (
            year_month_from_ms(end_decision_bar_ms - HOUR_MS)
            if end_decision_bar_ms is not None and end_decision_bar_ms >= HOUR_MS
            else None
        )
        frame = self._read_symbol_partitions(
            self.bars_dir,
            symbol,
            schema=BARS_1H_SCHEMA,
            sort_col="open_time_ms",
            columns=read_cols,
            min_year_month=min_ym,
            max_year_month=max_ym,
        )
        if not frame.empty:
            if start_open_ms is not None:
                frame = frame.loc[frame["open_time_ms"] >= start_open_ms]
            if end_decision_bar_ms is not None:
                frame = frame.loc[frame["decision_bar_ms"] <= end_decision_bar_ms]
            frame = frame.reset_index(drop=True)
        if columns is not None:
            return frame.loc[:, list(columns)]
        return frame

    def read_funding_rates(
        self,
        symbol: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        """Read committed Funding Settlement rows for one contract, sorted ascending."""
        min_ym = year_month_from_ms(start_ms) if start_ms is not None else None
        max_ym = year_month_from_ms(end_ms) if end_ms is not None else None
        frame = self._read_symbol_partitions(
            self.funding_dir,
            symbol,
            schema=FUNDING_RATES_SCHEMA,
            sort_col="funding_time_ms",
            min_year_month=min_ym,
            max_year_month=max_ym,
        )
        if frame.empty:
            return frame
        if start_ms is not None:
            frame = frame.loc[frame["funding_time_ms"] >= start_ms]
        if end_ms is not None:
            frame = frame.loc[frame["funding_time_ms"] <= end_ms]
        return frame.reset_index(drop=True)

    def read_contracts(self, *, latest_only: bool = True) -> pd.DataFrame:
        """Read committed versioned contract metadata (latest snapshot per contract by default)."""
        path = self.metadata_dir / "contracts.parquet"
        if not path.exists():
            return _empty_frame(CONTRACTS_SCHEMA)
        frame = pq.read_table(path, schema=CONTRACTS_SCHEMA).to_pandas()
        if frame.empty or not latest_only:
            return frame.sort_values(["symbol", "synced_at_ms"], kind="mergesort").reset_index(
                drop=True
            )
        return (
            frame.sort_values("synced_at_ms", kind="mergesort")
            .groupby("symbol", sort=True)
            .tail(1)
            .sort_values("symbol", kind="mergesort")
            .reset_index(drop=True)
        )

    def read_margin_brackets(
        self,
        symbol: str | None = None,
        *,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """Read committed tiered maintenance-margin brackets (latest version by default)."""
        path = self.metadata_dir / "margin_brackets.parquet"
        if not path.exists():
            return _empty_frame(MARGIN_BRACKETS_SCHEMA)
        frame = pq.read_table(path, schema=MARGIN_BRACKETS_SCHEMA).to_pandas()
        if symbol is not None:
            frame = frame.loc[frame["symbol"] == symbol.upper()].reset_index(drop=True)
        if frame.empty or not latest_only:
            return frame.sort_values(
                ["symbol", "synced_at_ms", "bracket"], kind="mergesort"
            ).reset_index(drop=True)
        max_sync_per_sym = frame.groupby("symbol")["synced_at_ms"].transform("max")
        latest = frame.loc[frame["synced_at_ms"] == max_sync_per_sym]
        return latest.sort_values(["symbol", "bracket"], kind="mergesort").reset_index(drop=True)

    def read_manifest(self) -> dict[str, Any] | None:
        """Read the latest sync manifest JSON if present."""
        path = self.metadata_dir / "sync_manifest.json"
        if not path.exists():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None

    def read_bars_partition(self, symbol: str, year_month: str) -> pd.DataFrame:
        """Read a single committed `bars_1h` month partition, or an empty frame if absent."""
        path = self.bars_partition_path(symbol, year_month)
        if not path.exists():
            return _empty_frame(BARS_1H_SCHEMA)
        return pq.read_table(path, schema=BARS_1H_SCHEMA).to_pandas()

    def read_funding_partition(self, symbol: str, year_month: str) -> pd.DataFrame:
        """Read a single committed `funding_rates` month partition, or an empty frame if absent."""
        path = self.funding_partition_path(symbol, year_month)
        if not path.exists():
            return _empty_frame(FUNDING_RATES_SCHEMA)
        return pq.read_table(path, schema=FUNDING_RATES_SCHEMA).to_pandas()

    def latest_decision_bar_ms(self, symbol: str) -> int | None:
        """Return the latest committed Decision Bar boundary for a contract, or None."""
        sym_dir = self.bars_dir / f"symbol={symbol.upper()}"
        if not sym_dir.exists():
            return None
        part_files = sorted(sym_dir.glob("year_month=*/part.parquet"))
        if not part_files:
            return None
        tail = pq.read_table(part_files[-1], columns=["decision_bar_ms"]).to_pandas()
        if tail.empty:
            return None
        return int(tail["decision_bar_ms"].max())

    def earliest_open_ms(self, symbol: str) -> int | None:
        """Return the earliest committed bar open time for a contract, or None."""
        sym_dir = self.bars_dir / f"symbol={symbol.upper()}"
        if not sym_dir.exists():
            return None
        part_files = sorted(sym_dir.glob("year_month=*/part.parquet"))
        if not part_files:
            return None
        head = pq.read_table(part_files[0], columns=["open_time_ms"]).to_pandas()
        if head.empty:
            return None
        return int(head["open_time_ms"].min())

    def transaction(self) -> StoreTransaction:
        """Start an atomic multi-partition pending-write transaction."""
        return StoreTransaction(self)
