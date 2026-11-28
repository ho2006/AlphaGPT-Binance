"""Aligned [T, N] FP64 market data panel and causal ParquetMarketStore loader."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pandas as pd

from alphagpt_binance.data.models import HOUR_MS, DataError
from alphagpt_binance.data.store import BARS_1H_SCHEMA, ParquetMarketStore
from alphagpt_binance.data.universe import UniverseResult
from alphagpt_binance.factors.ast import CANONICAL_FIELDS, FactorEvaluationError

_BARS_NUMERIC_FIELDS: frozenset[str] = frozenset(
    field.name for field in BARS_1H_SCHEMA if field.name in CANONICAL_FIELDS
)


@dataclass(frozen=True, slots=True)
class FactorPanel:
    """Immutable [T, N] FP64 market panel paired with a causal Universe mask."""

    decision_bars_ms: npt.NDArray[np.int64]
    symbols: tuple[str, ...]
    fields: Mapping[str, npt.NDArray[np.float64]]
    universe_mask: npt.NDArray[np.bool_]

    def __post_init__(self) -> None:
        bars = np.array(self.decision_bars_ms, dtype=np.int64, copy=True)
        if bars.ndim != 1 or bars.size == 0:
            raise ValueError("decision_bars_ms must be a non-empty 1D int64 array")
        if bars.size > 1 and not bool(np.all(np.diff(bars) > 0)):
            raise ValueError("decision_bars_ms must be strictly increasing")
        bars.setflags(write=False)

        normalized_symbols = tuple(sym.strip().upper() for sym in self.symbols)
        if not normalized_symbols or any(not sym for sym in normalized_symbols):
            raise ValueError("symbols must be a non-empty sequence of contract names")
        if len(set(normalized_symbols)) != len(normalized_symbols):
            raise ValueError("symbols must not contain duplicates")

        expected_shape = (int(bars.size), len(normalized_symbols))

        mask = np.array(self.universe_mask, dtype=bool, copy=True)
        if mask.shape != expected_shape:
            raise ValueError(
                f"universe_mask shape {mask.shape} does not match panel shape {expected_shape}"
            )
        mask.setflags(write=False)

        if not self.fields:
            raise ValueError("FactorPanel requires at least one market data field")
        immutable_fields: dict[str, npt.NDArray[np.float64]] = {}
        for name, raw_arr in self.fields.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Invalid field name: {name!r}")
            arr = np.array(raw_arr, dtype=np.float64, copy=True)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Field {name!r} shape {arr.shape} does not match panel shape {expected_shape}"
                )
            arr.setflags(write=False)
            immutable_fields[name] = arr

        object.__setattr__(self, "decision_bars_ms", bars)
        object.__setattr__(self, "symbols", normalized_symbols)
        object.__setattr__(self, "universe_mask", mask)
        object.__setattr__(self, "fields", MappingProxyType(immutable_fields))

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.decision_bars_ms.size), len(self.symbols))

    @property
    def field_names(self) -> frozenset[str]:
        return frozenset(self.fields.keys())

    def get_field(self, name: str) -> npt.NDArray[np.float64]:
        """Return the read-only [T, N] FP64 array for `name`, or raise FactorEvaluationError."""
        arr = self.fields.get(name)
        if arr is None:
            available = ", ".join(sorted(self.fields))
            raise FactorEvaluationError(
                f"Field {name!r} is missing from FactorPanel (available: {available})"
            )
        return arr

    def to_dataframe(self, values: npt.NDArray[np.float64]) -> pd.DataFrame:
        """Wrap a [T, N] Factor evaluation output in a DataFrame aligned to Decision Bars."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != self.shape:
            raise ValueError(f"Expected array shape {self.shape}, got {arr.shape}")
        return pd.DataFrame(
            arr,
            index=pd.Index(self.decision_bars_ms, name="decision_bar_ms"),
            columns=list(self.symbols),
        )


def _align_causal_funding(
    bar_times_ms: npt.NDArray[np.int64],
    has_bar_mask: npt.NDArray[np.bool_],
    funding_frame: pd.DataFrame,
) -> npt.NDArray[np.float64]:
    """Attach the latest settled funding rate at `funding_time_ms <= t` within its interval."""
    out = np.full(bar_times_ms.size, np.nan, dtype=np.float64)
    if funding_frame.empty or not bool(np.any(has_bar_mask)):
        return out

    f_times = funding_frame["funding_time_ms"].to_numpy(dtype=np.int64, copy=False)
    f_rates = funding_frame["funding_rate"].to_numpy(dtype=np.float64, copy=False)
    f_intervals = funding_frame["funding_interval_hours"].to_numpy(dtype=np.int64, copy=False)

    idx = np.searchsorted(f_times, bar_times_ms, side="right") - 1
    eligible = has_bar_mask & (idx >= 0)
    if not bool(np.any(eligible)):
        return out

    elig_rows = np.flatnonzero(eligible)
    matched = idx[elig_rows]
    age_ms = bar_times_ms[elig_rows] - f_times[matched]
    max_age_ms = np.maximum(f_intervals[matched], 1) * HOUR_MS
    in_interval = (age_ms >= 0) & (age_ms < max_age_ms)
    valid_rows = elig_rows[in_interval]
    out[valid_rows] = f_rates[matched[in_interval]]
    return out


def load_factor_panel(
    store: ParquetMarketStore,
    *,
    universe: UniverseResult | None = None,
    symbols: Sequence[str] | None = None,
    fields: Sequence[str] | None = None,
    start_decision_bar_ms: int | None = None,
    end_decision_bar_ms: int | None = None,
) -> FactorPanel:
    """Load an aligned [T, N] FP64 FactorPanel strictly causally from ParquetMarketStore."""
    if (
        start_decision_bar_ms is not None
        and end_decision_bar_ms is not None
        and start_decision_bar_ms > end_decision_bar_ms
    ):
        raise ValueError("start_decision_bar_ms must not exceed end_decision_bar_ms")

    requested_fields: tuple[str, ...]
    if fields is None:
        requested_fields = tuple(sorted(CANONICAL_FIELDS))
    else:
        requested_fields = tuple(dict.fromkeys(fields))
        unknown = [name for name in requested_fields if name not in CANONICAL_FIELDS]
        if unknown:
            raise ValueError(f"Unknown canonical market data field(s): {', '.join(unknown)}")
        if not requested_fields:
            raise ValueError("fields must contain at least one canonical market data field")

    bar_fields = tuple(name for name in requested_fields if name in _BARS_NUMERIC_FIELDS)
    need_funding = "funding_rate" in requested_fields

    target_bars: npt.NDArray[np.int64]
    target_symbols: tuple[str, ...]
    universe_mask: npt.NDArray[np.bool_]

    if universe is not None:
        mask_df = universe.tradable_mask
        if start_decision_bar_ms is not None:
            mask_df = mask_df.loc[mask_df.index >= start_decision_bar_ms]
        if end_decision_bar_ms is not None:
            mask_df = mask_df.loc[mask_df.index <= end_decision_bar_ms]
        if mask_df.empty:
            raise DataError("No Decision Bars remain in Universe mask for requested range")
        if symbols is not None:
            req_syms = tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
            missing_syms = [sym for sym in req_syms if sym not in mask_df.columns]
            if missing_syms:
                raise DataError(f"Requested contract(s) missing from Universe: {missing_syms}")
            mask_df = mask_df.loc[:, list(req_syms)]
        target_bars = mask_df.index.to_numpy(dtype=np.int64, copy=True)
        target_symbols = tuple(str(col).upper() for col in mask_df.columns)
        universe_mask = mask_df.to_numpy(dtype=bool, copy=True)
        effective_start_ms = int(target_bars[0])
        effective_end_ms = int(target_bars[-1])
        read_cols = ("decision_bar_ms", *bar_fields)
        per_symbol_bars: dict[str, pd.DataFrame] = {
            sym: store.read_bars_1h(
                sym,
                start_open_ms=effective_start_ms - HOUR_MS,
                end_decision_bar_ms=effective_end_ms,
                columns=read_cols,
            )
            for sym in target_symbols
        }
    else:
        resolved_symbols = (
            tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
            if symbols is not None
            else store.list_symbols()
        )
        if not resolved_symbols:
            raise DataError(f"No contracts available in store {store.root_dir}")
        read_cols = ("decision_bar_ms", *bar_fields)
        start_open = start_decision_bar_ms - HOUR_MS if start_decision_bar_ms is not None else None
        per_symbol_bars = {}
        all_bars: set[int] = set()
        for sym in resolved_symbols:
            frame = store.read_bars_1h(
                sym,
                start_open_ms=start_open,
                end_decision_bar_ms=end_decision_bar_ms,
                columns=read_cols,
            )
            if start_decision_bar_ms is not None and not frame.empty:
                frame = frame.loc[frame["decision_bar_ms"] >= start_decision_bar_ms].reset_index(
                    drop=True
                )
            per_symbol_bars[sym] = frame
            if not frame.empty:
                all_bars.update(int(x) for x in frame["decision_bar_ms"].to_numpy(dtype=np.int64))
        if not all_bars:
            raise DataError(f"No committed 1-hour bars found in store {store.root_dir}")
        target_bars = np.array(sorted(all_bars), dtype=np.int64)
        target_symbols = resolved_symbols
        universe_mask = np.zeros((target_bars.size, len(target_symbols)), dtype=bool)
        effective_end_ms = int(target_bars[-1])

    t_len = int(target_bars.size)
    n_syms = len(target_symbols)
    arrays: dict[str, npt.NDArray[np.float64]] = {
        name: np.full((t_len, n_syms), np.nan, dtype=np.float64) for name in requested_fields
    }

    for col_idx, sym in enumerate(target_symbols):
        frame = per_symbol_bars[sym]
        has_bar = np.zeros(t_len, dtype=bool)
        if not frame.empty:
            sym_bars = frame["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
            pos = np.searchsorted(target_bars, sym_bars)
            in_bounds = (pos < t_len) & (target_bars[np.minimum(pos, t_len - 1)] == sym_bars)
            matched_rows = pos[in_bounds]
            matched_src = np.flatnonzero(in_bounds)
            has_bar[matched_rows] = True
            if universe is None:
                universe_mask[matched_rows, col_idx] = True
            for field_name in bar_fields:
                vals = frame[field_name].to_numpy(dtype=np.float64, copy=False)
                arrays[field_name][matched_rows, col_idx] = vals[matched_src]

        if need_funding:
            funding_frame = store.read_funding_rates(sym, end_ms=effective_end_ms)
            arrays["funding_rate"][:, col_idx] = _align_causal_funding(
                target_bars, has_bar, funding_frame
            )

    return FactorPanel(
        decision_bars_ms=target_bars,
        symbols=target_symbols,
        fields=arrays,
        universe_mask=universe_mask,
    )
