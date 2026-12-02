"""Strictly causal dynamic Universe builder with rank persistence and delisting handling."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from alphagpt_binance.data.models import DAY_MS, HOUR_MS, ContractSpec, DataError
from alphagpt_binance.data.store import (
    ParquetMarketStore,
    commit_pending_files,
    rollback_pending_files,
    write_temp_json,
    write_temp_parquet,
)
from alphagpt_binance.runtime.clock import ensure_utc, to_utc_ms

RebalanceFrequency = Literal["weekly", "monthly"]
ContractExclusionReason = Literal[
    "delivery_or_non_perpetual",
    "non_usdt_contract",
    "stablecoin",
    "index",
]
UniverseEventAction = Literal["enter", "exit"]
UniverseEventReason = Literal[
    "rank_enter",
    "rank_exit",
    "impending_delisting",
    "delisted",
    "trading_halt",
    "ineligible",
]

DEFAULT_STABLECOIN_BASE_ASSETS: frozenset[str] = frozenset(
    {
        "AEUR",
        "BFUSD",
        "BUSD",
        "CRVUSD",
        "DAI",
        "EUR",
        "EURC",
        "EURI",
        "FDUSD",
        "FRAX",
        "GBP",
        "GHO",
        "GUSD",
        "LUSD",
        "PAX",
        "PYUSD",
        "RLUSD",
        "SUSD",
        "TUSD",
        "USD1",
        "USDC",
        "USDD",
        "USDE",
        "USDJ",
        "USDP",
        "USDS",
        "USDT",
        "UST",
        "USTC",
        "XUSD",
    }
)

DEFAULT_INDEX_BASE_ASSETS: frozenset[str] = frozenset(
    {
        "BLUEBIRD",
        "BTCDOM",
        "DEFI",
        "FOOTBALL",
    }
)

_SETTLING_STATUSES: frozenset[str] = frozenset({"SETTLING", "PRE_DELIVERING", "DELIVERING"})
_DELISTED_STATUSES: frozenset[str] = frozenset({"CLOSE", "DELIVERED", "DELISTED"})
_MAX_DECISION_CADENCE_MS: int = 8 * HOUR_MS

UNIVERSE_SCHEDULE_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("member_count", pa.int32()),
        ("eligible_count", pa.int32()),
        ("turnover", pa.float64()),
        ("members", pa.list_(pa.string())),
        ("entered", pa.list_(pa.string())),
        ("exited", pa.list_(pa.string())),
        ("mid_period_exited", pa.list_(pa.string())),
    ]
)

UNIVERSE_EVENTS_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("symbol", pa.string()),
        ("action", pa.string()),
        ("reason", pa.string()),
        ("force_flatten", pa.bool_()),
        ("rank", pa.int32()),
        ("rolling_quote_volume", pa.float64()),
        ("delivery_date_ms", pa.int64()),
    ]
)


def _format_utc_ms(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000, tz=UTC).isoformat().replace("+00:00", "Z")


def _ceil_decision_cadence_ms(bar_ms: int) -> int:
    """Round `bar_ms` up to the next 8-hour UTC boundary so 1h/4h/8h portfolios observe exits."""
    return ((bar_ms + _MAX_DECISION_CADENCE_MS - 1) // _MAX_DECISION_CADENCE_MS) * (
        _MAX_DECISION_CADENCE_MS
    )


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    """Configuration for causal dynamic Universe construction.

    `delisting_lead_hours` controls how many hours before a scheduled `delivery_date_ms`
    an active contract is removed from the tradable Universe and marked for forced
    flattening (set to `0` to disable advance pre-delisting lead on backfilled metadata).
    """

    frequency: RebalanceFrequency = "weekly"
    enter_rank: int = 25
    exit_rank: int = 35
    min_listing_days: int = 30
    volume_lookback_days: int = 30
    delisting_lead_hours: int = 24
    excluded_stablecoin_bases: frozenset[str] = field(
        default_factory=lambda: DEFAULT_STABLECOIN_BASE_ASSETS
    )
    excluded_index_bases: frozenset[str] = field(default_factory=lambda: DEFAULT_INDEX_BASE_ASSETS)

    def __post_init__(self) -> None:
        if self.frequency not in ("weekly", "monthly"):
            raise ValueError(
                f"Unsupported frequency {self.frequency!r}; expected 'weekly' or 'monthly'"
            )
        if self.enter_rank < 1:
            raise ValueError(f"enter_rank must be >= 1, got {self.enter_rank}")
        if self.exit_rank < self.enter_rank:
            raise ValueError(
                f"exit_rank ({self.exit_rank}) must be >= enter_rank ({self.enter_rank})"
            )
        if self.min_listing_days < 1:
            raise ValueError(f"min_listing_days must be >= 1, got {self.min_listing_days}")
        if self.volume_lookback_days < 1:
            raise ValueError(f"volume_lookback_days must be >= 1, got {self.volume_lookback_days}")
        if self.delisting_lead_hours < 0:
            raise ValueError(f"delisting_lead_hours must be >= 0, got {self.delisting_lead_hours}")
        object.__setattr__(
            self,
            "excluded_stablecoin_bases",
            frozenset(s.strip().upper() for s in self.excluded_stablecoin_bases if s.strip()),
        )
        object.__setattr__(
            self,
            "excluded_index_bases",
            frozenset(s.strip().upper() for s in self.excluded_index_bases if s.strip()),
        )


@dataclass(frozen=True, slots=True)
class _ContractMetaVersion:
    contract_type: str
    status: str
    base_asset: str
    quote_asset: str
    margin_asset: str
    onboard_date_ms: int | None
    delivery_date_ms: int | None
    synced_at_ms: int


@dataclass(frozen=True, slots=True)
class _DelistingTrigger:
    reason: UniverseEventReason
    delivery_date_ms: int | None
    flatten_until_ms: int


@dataclass(frozen=True, slots=True)
class _SymbolVolumeHistory:
    symbol: str
    decision_bars_ms: npt.NDArray[np.int64]
    prefix_quote_volume: npt.NDArray[np.float64]

    def has_bar_at(self, decision_bar_ms: int) -> bool:
        idx = bisect_left(self.decision_bars_ms, decision_bar_ms)
        return (
            idx < len(self.decision_bars_ms) and int(self.decision_bars_ms[idx]) == decision_bar_ms
        )

    def rolling_quote_volume_if_continuous(
        self,
        decision_bar_ms: int,
        *,
        required_continuous_hours: int,
        volume_lookback_hours: int,
    ) -> float | None:
        """Return rolling quote volume strictly using bars with `decision_bar_ms <= t`."""
        idx_end = bisect_left(self.decision_bars_ms, decision_bar_ms)
        if (
            idx_end >= len(self.decision_bars_ms)
            or int(self.decision_bars_ms[idx_end]) != decision_bar_ms
        ):
            return None

        req_start_idx = idx_end - (required_continuous_hours - 1)
        if req_start_idx < 0:
            return None
        expected_req_start_ms = decision_bar_ms - (required_continuous_hours - 1) * HOUR_MS
        if int(self.decision_bars_ms[req_start_idx]) != expected_req_start_ms:
            return None

        vol_start_idx = idx_end - (volume_lookback_hours - 1)
        rolling_qv = float(
            self.prefix_quote_volume[idx_end + 1] - self.prefix_quote_volume[vol_start_idx]
        )
        if not math.isfinite(rolling_qv) or rolling_qv <= 0.0:
            return None
        return rolling_qv


@dataclass(frozen=True, slots=True)
class UniverseEvent:
    """Recorded Universe entry, exit, delisting, or trading-halt transition."""

    decision_bar_ms: int
    decision_bar_utc: str
    symbol: str
    action: UniverseEventAction
    reason: UniverseEventReason
    force_flatten: bool
    rank: int | None
    rolling_quote_volume: float | None
    delivery_date_ms: int | None = None


@dataclass(frozen=True, slots=True)
class UniverseSnapshot:
    """Rebalance boundary snapshot of Universe membership and rotation turnover."""

    decision_bar_ms: int
    decision_bar_utc: str
    members: tuple[str, ...]
    entered: tuple[str, ...]
    exited: tuple[str, ...]
    mid_period_exited: tuple[str, ...]
    eligible_count: int
    turnover: float


@dataclass(frozen=True, slots=True)
class UniverseSummary:
    """Structured summary statistics for a causal dynamic Universe run."""

    start_utc: str
    end_utc: str
    frequency: RebalanceFrequency
    enter_rank: int
    exit_rank: int
    min_listing_days: int
    volume_lookback_days: int
    delisting_lead_hours: int
    decision_bar_count: int
    rebalance_count: int
    total_store_symbols: int
    excluded_contract_count: int
    excluded_by_reason: dict[str, int]
    unique_member_count: int
    min_member_count: int
    max_member_count: int
    mean_member_count: float
    mean_rebalance_turnover: float
    max_rebalance_turnover: float
    total_entries: int
    total_exits: int
    rank_exit_count: int
    delisting_exit_count: int
    halt_exit_count: int
    force_flatten_event_count: int
    initial_members: tuple[str, ...]
    final_members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UniverseResult:
    """Output of causal dynamic Universe construction over Decision Bars."""

    config: UniverseConfig
    tradable_mask: pd.DataFrame
    force_flatten_mask: pd.DataFrame
    snapshots: tuple[UniverseSnapshot, ...]
    events: tuple[UniverseEvent, ...]
    excluded_contracts: dict[str, ContractExclusionReason]
    summary: UniverseSummary
    _snapshot_times: tuple[int, ...] = field(repr=False)
    _snapshot_members: tuple[tuple[str, ...], ...] = field(repr=False)

    def members_at(self, decision_bar_ms: int) -> tuple[str, ...]:
        """Return active Universe contracts at `decision_bar_ms` in rebalance rank order."""
        if decision_bar_ms not in self.tradable_mask.index:
            raise KeyError(f"Decision Bar {decision_bar_ms} not found in Universe mask")
        row = self.tradable_mask.loc[decision_bar_ms]
        active = {str(sym) for sym, flag in row.items() if bool(flag)}
        if not active:
            return ()
        pos = bisect_right(self._snapshot_times, decision_bar_ms) - 1
        if pos >= 0:
            ordered = [sym for sym in self._snapshot_members[pos] if sym in active]
            if len(ordered) == len(active):
                return tuple(ordered)
        return tuple(sorted(active))

    def force_flatten_at(self, decision_bar_ms: int) -> tuple[str, ...]:
        """Return contracts requiring forced target-exposure zeroing at `decision_bar_ms`."""
        if decision_bar_ms not in self.force_flatten_mask.index:
            raise KeyError(f"Decision Bar {decision_bar_ms} not found in force-flatten mask")
        row = self.force_flatten_mask.loc[decision_bar_ms]
        return tuple(str(sym) for sym, flag in row.items() if bool(flag))

    def to_report_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable structured report of summary, schedule, and events."""
        return {
            "summary": asdict(self.summary),
            "excluded_contracts": dict(self.excluded_contracts),
            "snapshots": [asdict(snap) for snap in self.snapshots],
            "events": [asdict(ev) for ev in self.events],
        }

    def format_text_report(self) -> str:
        """Render a concise, human-readable Universe summary, schedule, and exit digest."""
        s = self.summary
        lines = [
            (
                f"Universe summary [{s.start_utc} .. {s.end_utc}] | "
                f"frequency={s.frequency} | rank_band=enter<={s.enter_rank}/exit>{s.exit_rank} | "
                f"min_listing={s.min_listing_days}d | delisting_lead={s.delisting_lead_hours}h"
            ),
            (
                f"Decision Bars={s.decision_bar_count} | rebalances={s.rebalance_count} | "
                f"members(min/mean/max)={s.min_member_count}/"
                f"{s.mean_member_count:.1f}/{s.max_member_count} | "
                f"unique={s.unique_member_count} | excluded={s.excluded_contract_count}"
            ),
            (
                f"Rotation turnover(mean/max)={s.mean_rebalance_turnover:.2%}/"
                f"{s.max_rebalance_turnover:.2%} | entries={s.total_entries} | "
                f"exits={s.total_exits} (rank={s.rank_exit_count}, "
                f"delisting={s.delisting_exit_count}, halt={s.halt_exit_count}) | "
                f"force_flatten_events={s.force_flatten_event_count}"
            ),
        ]
        if s.excluded_by_reason:
            reasons = ", ".join(f"{k}={v}" for k, v in s.excluded_by_reason.items())
            lines.append(f"Excluded contracts: {reasons}")

        if self.snapshots:
            lines.append("Rebalance schedule:")
            for snap in self.snapshots:
                members_str = ", ".join(snap.members)
                mid_note = (
                    f" | mid_period=-{len(snap.mid_period_exited)}"
                    if snap.mid_period_exited
                    else ""
                )
                lines.append(
                    f"  {snap.decision_bar_utc} | n={len(snap.members)} | "
                    f"+{len(snap.entered)}/-{len(snap.exited)}{mid_note} | "
                    f"turnover={snap.turnover:.2%} | [{members_str}]"
                )
        else:
            lines.append("Active Universe composition (no rebalance boundary in range):")
            lines.append(f"  start ({s.start_utc}): [{', '.join(s.initial_members)}]")
            if s.final_members != s.initial_members:
                lines.append(f"  end ({s.end_utc}): [{', '.join(s.final_members)}]")

        exit_events = [ev for ev in self.events if ev.action == "exit"]
        if exit_events:
            lines.append("Exit & delisting events:")
            for ev in exit_events:
                lines.append(
                    f"  {ev.decision_bar_utc} | {ev.symbol} | reason={ev.reason} | "
                    f"force_flatten={ev.force_flatten}"
                )
        return "\n".join(lines) + "\n"

    def export(self, output_dir: Path | str) -> dict[str, Path]:
        """Atomically export masks, schedule, events, and JSON summary into `output_dir`."""
        return export_universe_result(self, output_dir)


def export_universe_result(result: UniverseResult, output_dir: Path | str) -> dict[str, Path]:
    """Atomically write Universe Parquet masks, schedule, events, and JSON summary."""
    root = Path(output_dir)
    mask_schema = pa.schema(
        [
            ("decision_bar_ms", pa.int64()),
            *((str(col), pa.bool_()) for col in result.tradable_mask.columns),
        ]
    )
    schedule_frame = (
        pd.DataFrame(
            {
                "decision_bar_ms": [s.decision_bar_ms for s in result.snapshots],
                "decision_bar_utc": [s.decision_bar_utc for s in result.snapshots],
                "member_count": [len(s.members) for s in result.snapshots],
                "eligible_count": [s.eligible_count for s in result.snapshots],
                "turnover": [s.turnover for s in result.snapshots],
                "members": [list(s.members) for s in result.snapshots],
                "entered": [list(s.entered) for s in result.snapshots],
                "exited": [list(s.exited) for s in result.snapshots],
                "mid_period_exited": [list(s.mid_period_exited) for s in result.snapshots],
            }
        )
        if result.snapshots
        else pa.Table.from_pylist([], schema=UNIVERSE_SCHEDULE_SCHEMA).to_pandas()
    )
    events_frame = (
        pd.DataFrame(
            {
                "decision_bar_ms": [ev.decision_bar_ms for ev in result.events],
                "decision_bar_utc": [ev.decision_bar_utc for ev in result.events],
                "symbol": [ev.symbol for ev in result.events],
                "action": [ev.action for ev in result.events],
                "reason": [ev.reason for ev in result.events],
                "force_flatten": [ev.force_flatten for ev in result.events],
                "rank": [ev.rank for ev in result.events],
                "rolling_quote_volume": [ev.rolling_quote_volume for ev in result.events],
                "delivery_date_ms": [ev.delivery_date_ms for ev in result.events],
            }
        )
        if result.events
        else pa.Table.from_pylist([], schema=UNIVERSE_EVENTS_SCHEMA).to_pandas()
    )

    targets = {
        "tradable_mask": root / "tradable_mask.parquet",
        "force_flatten_mask": root / "force_flatten_mask.parquet",
        "schedule": root / "schedule.parquet",
        "events": root / "events.parquet",
        "summary": root / "summary.json",
    }
    pending: list[tuple[Path, Path]] = []
    try:
        parquet_jobs: tuple[tuple[str, pd.DataFrame, pa.Schema], ...] = (
            ("tradable_mask", result.tradable_mask.reset_index(), mask_schema),
            ("force_flatten_mask", result.force_flatten_mask.reset_index(), mask_schema),
            ("schedule", schedule_frame, UNIVERSE_SCHEDULE_SCHEMA),
            ("events", events_frame, UNIVERSE_EVENTS_SCHEMA),
        )
        for key, frame, schema in parquet_jobs:
            target = targets[key]
            pending.append((write_temp_parquet(frame, target, schema), target))
        pending.append(
            (write_temp_json(result.to_report_dict(), targets["summary"]), targets["summary"])
        )
        commit_pending_files(pending)
    except Exception:
        rollback_pending_files(pending)
        raise
    return targets


def _load_contract_versions(
    store: ParquetMarketStore,
) -> dict[str, tuple[_ContractMetaVersion, ...]]:
    df = store.read_contracts(latest_only=False)
    if df.empty:
        return {}
    versions: dict[str, list[_ContractMetaVersion]] = {}
    for row in df.itertuples(index=False):
        sym = str(row.symbol).upper()
        onboard_raw = row.onboard_date_ms
        delivery_raw = row.delivery_date_ms
        onboard_ms = None if pd.isna(onboard_raw) else int(onboard_raw)
        delivery_ms = None if pd.isna(delivery_raw) else int(delivery_raw)
        versions.setdefault(sym, []).append(
            _ContractMetaVersion(
                contract_type=str(row.contract_type).upper(),
                status=str(row.status).upper(),
                base_asset=str(row.base_asset).upper(),
                quote_asset=str(row.quote_asset).upper(),
                margin_asset=str(row.margin_asset).upper(),
                onboard_date_ms=onboard_ms,
                delivery_date_ms=delivery_ms,
                synced_at_ms=int(row.synced_at_ms),
            )
        )
    return {
        sym: tuple(sorted(items, key=lambda v: v.synced_at_ms)) for sym, items in versions.items()
    }


def _static_exclusion_reason(
    symbol: str,
    meta: _ContractMetaVersion | None,
    config: UniverseConfig,
) -> ContractExclusionReason | None:
    sym = symbol.upper()
    if "_" in sym:
        return "delivery_or_non_perpetual"
    if meta is not None:
        if "INDEX" in meta.contract_type:
            return "index"
        if meta.contract_type != "PERPETUAL":
            return "delivery_or_non_perpetual"
        if meta.quote_asset != "USDT" or meta.margin_asset != "USDT":
            return "non_usdt_contract"
        base_asset = meta.base_asset
    else:
        if not sym.endswith("USDT"):
            return "non_usdt_contract"
        base_asset = sym.removesuffix("USDT")

    if base_asset in config.excluded_stablecoin_bases:
        return "stablecoin"
    if (
        base_asset in config.excluded_index_bases
        or base_asset.endswith("INDEX")
        or base_asset.endswith("DOM")
    ):
        return "index"
    return None


def _resolve_meta_at(
    versions: tuple[_ContractMetaVersion, ...] | None,
    bar_ms: int,
) -> tuple[_ContractMetaVersion | None, bool]:
    """Return `(meta_version, observed_live)` known causally at `bar_ms`.

    When metadata versions exist with `synced_at_ms <= bar_ms`, returns the latest such
    point-in-time version with `observed_live=True` (future metadata versions remain invisible).
    When all metadata snapshots were backfilled after `bar_ms` (`synced_at_ms > bar_ms`),
    returns the earliest snapshot with `observed_live=False`: future `status="DELISTED"` is
    ignored to prevent survivorship bias, while scheduled `delivery_date_ms` models Binance's
    advance delisting notice within `delisting_lead_hours`.
    """
    if not versions:
        return None, False
    latest_le: _ContractMetaVersion | None = None
    for ver in versions:
        if ver.synced_at_ms <= bar_ms:
            latest_le = ver
        else:
            break
    if latest_le is not None:
        return latest_le, True
    return versions[0], False


def _delisting_trigger_at(
    meta: _ContractMetaVersion | None,
    *,
    observed_live: bool,
    bar_ms: int,
    delisting_lead_ms: int,
) -> _DelistingTrigger | None:
    """Return a `_DelistingTrigger` when scheduled delisting or live status triggers at `bar_ms`."""
    if meta is None:
        return None
    delivery_ms = meta.delivery_date_ms
    if delivery_ms is not None and bar_ms + delisting_lead_ms >= delivery_ms:
        if bar_ms < delivery_ms:
            return _DelistingTrigger(
                reason="impending_delisting",
                delivery_date_ms=delivery_ms,
                flatten_until_ms=delivery_ms,
            )
        return _DelistingTrigger(
            reason="delisted",
            delivery_date_ms=delivery_ms,
            flatten_until_ms=_ceil_decision_cadence_ms(bar_ms),
        )
    if observed_live and (meta.status in _SETTLING_STATUSES or meta.status in _DELISTED_STATUSES):
        reason: UniverseEventReason = (
            "impending_delisting" if meta.status in _SETTLING_STATUSES else "delisted"
        )
        if delivery_ms is not None and bar_ms <= delivery_ms <= bar_ms + delisting_lead_ms:
            flatten_until = max(delivery_ms, _ceil_decision_cadence_ms(bar_ms))
        else:
            flatten_until = _ceil_decision_cadence_ms(bar_ms)
        return _DelistingTrigger(
            reason=reason,
            delivery_date_ms=delivery_ms,
            flatten_until_ms=flatten_until,
        )
    return None


def _make_exit_event(
    *,
    bar_ms: int,
    bar_utc: str,
    symbol: str,
    reason: UniverseEventReason,
    rank: int | None = None,
    rolling_quote_volume: float | None = None,
    delivery_date_ms: int | None = None,
) -> UniverseEvent:
    return UniverseEvent(
        decision_bar_ms=bar_ms,
        decision_bar_utc=bar_utc,
        symbol=symbol,
        action="exit",
        reason=reason,
        force_flatten=True,
        rank=rank,
        rolling_quote_volume=rolling_quote_volume,
        delivery_date_ms=delivery_date_ms,
    )


def _compute_set_turnover(prev_members: set[str], curr_members: set[str]) -> float:
    if not prev_members:
        return 0.0
    denom = len(prev_members) + len(curr_members)
    if denom == 0:
        return 0.0
    return len(prev_members ^ curr_members) / denom


def _next_boundary_ms(epoch_ms: int, frequency: RebalanceFrequency) -> int:
    dt = datetime.fromtimestamp(epoch_ms / 1000, tz=UTC)
    day_start = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
    if day_start < dt:
        day_start += timedelta(days=1)
    if frequency == "weekly":
        days_ahead = (7 - day_start.weekday()) % 7
        return to_utc_ms(day_start + timedelta(days=days_ahead))
    if day_start.day == 1:
        return to_utc_ms(day_start)
    if day_start.month == 12:
        return to_utc_ms(datetime(day_start.year + 1, 1, 1, tzinfo=UTC))
    return to_utc_ms(datetime(day_start.year, day_start.month + 1, 1, tzinfo=UTC))


def _advance_boundary_ms(boundary_ms: int, frequency: RebalanceFrequency) -> int:
    if frequency == "weekly":
        return boundary_ms + 7 * DAY_MS
    dt = datetime.fromtimestamp(boundary_ms / 1000, tz=UTC)
    if dt.month == 12:
        return to_utc_ms(datetime(dt.year + 1, 1, 1, tzinfo=UTC))
    return to_utc_ms(datetime(dt.year, dt.month + 1, 1, tzinfo=UTC))


def _build_dynamic_universe_core(
    *,
    histories: Mapping[str, _SymbolVolumeHistory],
    meta_versions: Mapping[str, tuple[_ContractMetaVersion, ...]],
    config: UniverseConfig,
    start_ms: int | None,
    end_ms: int | None,
) -> UniverseResult:
    if not histories:
        raise DataError("No committed 1-hour bars available at or before requested end")

    all_decision_bars: set[int] = set()
    for hist in histories.values():
        all_decision_bars.update(int(x) for x in hist.decision_bars_ms)

    sorted_symbols = tuple(sorted(histories))
    excluded_contracts: dict[str, ContractExclusionReason] = {}
    eligible_candidates: list[str] = []
    for symbol in sorted_symbols:
        versions = meta_versions.get(symbol)
        earliest_meta = versions[0] if versions else None
        excl_reason = _static_exclusion_reason(symbol, earliest_meta, config)
        if excl_reason is not None:
            excluded_contracts[symbol] = excl_reason
        else:
            eligible_candidates.append(symbol)

    full_grid = sorted(all_decision_bars)
    effective_start_ms = start_ms if start_ms is not None else full_grid[0]
    effective_end_ms = end_ms if end_ms is not None else full_grid[-1]
    output_grid = [bar for bar in full_grid if effective_start_ms <= bar <= effective_end_ms]
    if not output_grid:
        raise DataError(
            f"No Decision Bars found in requested range [{effective_start_ms}, {effective_end_ms}]"
        )

    resolved_cfg = config
    sym_to_col = {sym: idx for idx, sym in enumerate(sorted_symbols)}
    required_continuous_hours = (
        max(resolved_cfg.min_listing_days, resolved_cfg.volume_lookback_days) * 24
    )
    volume_lookback_hours = resolved_cfg.volume_lookback_days * 24
    min_listing_ms = resolved_cfg.min_listing_days * DAY_MS
    delisting_lead_ms = resolved_cfg.delisting_lead_hours * HOUR_MS

    rebalance_set: set[int] = set()
    boundary = _next_boundary_ms(full_grid[0], resolved_cfg.frequency)
    while boundary <= effective_end_ms:
        rebalance_set.add(boundary)
        boundary = _advance_boundary_ms(boundary, resolved_cfg.frequency)

    eval_grid = [bar for bar in full_grid if bar <= effective_end_ms]
    output_bar_to_row = {bar: idx for idx, bar in enumerate(output_grid)}
    tradable_arr = np.zeros((len(output_grid), len(sorted_symbols)), dtype=bool)
    force_flatten_arr = np.zeros((len(output_grid), len(sorted_symbols)), dtype=bool)

    active_members: list[str] = []
    prev_snapshot_set: set[str] = set()
    mid_period_exits_since_snapshot: list[str] = []
    flatten_until_by_sym: dict[str, int] = {}
    all_snapshots: list[UniverseSnapshot] = []
    output_snapshots: list[UniverseSnapshot] = []
    output_events: list[UniverseEvent] = []
    output_transition_turnovers: list[float] = []

    for bar_ms in eval_grid:
        in_output_window = effective_start_ms <= bar_ms <= effective_end_ms
        expired_flattens = [sym for sym, until in flatten_until_by_sym.items() if until < bar_ms]
        for sym in expired_flattens:
            del flatten_until_by_sym[sym]

        if bar_ms in rebalance_set:
            ranked_entries: list[tuple[float, str]] = []
            delisting_by_sym: dict[str, _DelistingTrigger] = {}
            for sym in eligible_candidates:
                hist = histories[sym]
                meta, observed_live = _resolve_meta_at(meta_versions.get(sym), bar_ms)
                trigger = _delisting_trigger_at(
                    meta,
                    observed_live=observed_live,
                    bar_ms=bar_ms,
                    delisting_lead_ms=delisting_lead_ms,
                )
                if trigger is not None:
                    delisting_by_sym[sym] = trigger
                    continue
                onboard_ms = meta.onboard_date_ms if meta is not None else None
                if onboard_ms is not None and (bar_ms - onboard_ms) < min_listing_ms:
                    continue
                rolling_qv = hist.rolling_quote_volume_if_continuous(
                    bar_ms,
                    required_continuous_hours=required_continuous_hours,
                    volume_lookback_hours=volume_lookback_hours,
                )
                if rolling_qv is None:
                    continue
                ranked_entries.append((rolling_qv, sym))

            ranked_entries.sort(key=lambda item: (-item[0], item[1]))
            rank_by_sym = {sym: rank for rank, (_qv, sym) in enumerate(ranked_entries, start=1)}
            qv_by_sym = {sym: qv for qv, sym in ranked_entries}
            prev_set = set(active_members)
            new_members: list[str] = []
            for _qv, sym in ranked_entries:
                rank = rank_by_sym[sym]
                if sym in prev_set:
                    if rank <= resolved_cfg.exit_rank:
                        new_members.append(sym)
                elif rank <= resolved_cfg.enter_rank:
                    new_members.append(sym)

            new_set = set(new_members)
            entered = tuple(sym for sym in new_members if sym not in prev_set)
            exited = tuple(sym for sym in active_members if sym not in new_set)
            bar_utc = _format_utc_ms(bar_ms)

            for sym in exited:
                trigger = delisting_by_sym.get(sym)
                sym_rank = rank_by_sym.get(sym)
                delivery_ms_out: int | None = None
                if trigger is not None:
                    exit_reason = trigger.reason
                    delivery_ms_out = trigger.delivery_date_ms
                    flatten_until = trigger.flatten_until_ms
                elif not histories[sym].has_bar_at(bar_ms):
                    exit_reason = "trading_halt"
                    flatten_until = _ceil_decision_cadence_ms(bar_ms)
                elif sym_rank is not None:
                    exit_reason = "rank_exit"
                    flatten_until = bar_ms
                else:
                    exit_reason = "ineligible"
                    flatten_until = bar_ms
                flatten_until_by_sym[sym] = flatten_until
                if in_output_window:
                    output_events.append(
                        _make_exit_event(
                            bar_ms=bar_ms,
                            bar_utc=bar_utc,
                            symbol=sym,
                            reason=exit_reason,
                            rank=sym_rank,
                            rolling_quote_volume=qv_by_sym.get(sym),
                            delivery_date_ms=delivery_ms_out,
                        )
                    )

            for sym in entered:
                flatten_until_by_sym.pop(sym, None)
                if in_output_window:
                    output_events.append(
                        UniverseEvent(
                            decision_bar_ms=bar_ms,
                            decision_bar_utc=bar_utc,
                            symbol=sym,
                            action="enter",
                            reason="rank_enter",
                            force_flatten=False,
                            rank=rank_by_sym[sym],
                            rolling_quote_volume=qv_by_sym[sym],
                        )
                    )

            turnover = _compute_set_turnover(prev_snapshot_set, new_set)
            had_prev_snapshot = bool(prev_snapshot_set)
            mid_exited_tuple = tuple(dict.fromkeys(mid_period_exits_since_snapshot))
            mid_period_exits_since_snapshot.clear()
            active_members = new_members
            prev_snapshot_set = new_set

            snap = UniverseSnapshot(
                decision_bar_ms=bar_ms,
                decision_bar_utc=bar_utc,
                members=tuple(active_members),
                entered=entered,
                exited=exited,
                mid_period_exited=mid_exited_tuple,
                eligible_count=len(ranked_entries),
                turnover=turnover,
            )
            all_snapshots.append(snap)
            if in_output_window:
                output_snapshots.append(snap)
                if had_prev_snapshot:
                    output_transition_turnovers.append(turnover)
        elif active_members:
            surviving: list[str] = []
            bar_utc = _format_utc_ms(bar_ms)
            for sym in active_members:
                meta, observed_live = _resolve_meta_at(meta_versions.get(sym), bar_ms)
                trigger = _delisting_trigger_at(
                    meta,
                    observed_live=observed_live,
                    bar_ms=bar_ms,
                    delisting_lead_ms=delisting_lead_ms,
                )
                if trigger is not None:
                    flatten_until_by_sym[sym] = trigger.flatten_until_ms
                    mid_period_exits_since_snapshot.append(sym)
                    if in_output_window:
                        output_events.append(
                            _make_exit_event(
                                bar_ms=bar_ms,
                                bar_utc=bar_utc,
                                symbol=sym,
                                reason=trigger.reason,
                                delivery_date_ms=trigger.delivery_date_ms,
                            )
                        )
                    continue
                if not histories[sym].has_bar_at(bar_ms):
                    flatten_until_by_sym[sym] = _ceil_decision_cadence_ms(bar_ms)
                    mid_period_exits_since_snapshot.append(sym)
                    if in_output_window:
                        output_events.append(
                            _make_exit_event(
                                bar_ms=bar_ms,
                                bar_utc=bar_utc,
                                symbol=sym,
                                reason="trading_halt",
                            )
                        )
                    continue
                surviving.append(sym)
            active_members = surviving

        out_row = output_bar_to_row.get(bar_ms)
        if out_row is not None:
            for sym in active_members:
                tradable_arr[out_row, sym_to_col[sym]] = True
            for sym in flatten_until_by_sym:
                force_flatten_arr[out_row, sym_to_col[sym]] = True

    index = pd.Index(output_grid, dtype=np.int64, name="decision_bar_ms")
    tradable_mask = pd.DataFrame(tradable_arr, index=index, columns=list(sorted_symbols))
    force_flatten_mask = pd.DataFrame(force_flatten_arr, index=index, columns=list(sorted_symbols))

    excluded_by_reason: dict[str, int] = {}
    for excl in excluded_contracts.values():
        excluded_by_reason[excl] = excluded_by_reason.get(excl, 0) + 1
    excluded_by_reason = dict(sorted(excluded_by_reason.items()))

    bar_member_counts = tradable_arr.sum(axis=1)
    populated_bar_counts = bar_member_counts[bar_member_counts > 0]
    unique_members = {
        sym for col_idx, sym in enumerate(sorted_symbols) if tradable_arr[:, col_idx].any()
    }
    total_entries = sum(1 for ev in output_events if ev.action == "enter")
    total_exits = sum(1 for ev in output_events if ev.action == "exit")
    rank_exit_count = sum(
        1 for ev in output_events if ev.action == "exit" and ev.reason == "rank_exit"
    )
    delisting_exit_count = sum(
        1
        for ev in output_events
        if ev.action == "exit" and ev.reason in ("impending_delisting", "delisted")
    )
    halt_exit_count = sum(
        1
        for ev in output_events
        if ev.action == "exit" and ev.reason in ("trading_halt", "ineligible")
    )
    force_flatten_event_count = sum(1 for ev in output_events if ev.force_flatten)

    snapshot_times = tuple(snap.decision_bar_ms for snap in all_snapshots)
    snapshot_members = tuple(snap.members for snap in all_snapshots)

    def _ordered_active_at(bar_ms_val: int, row_idx: int) -> tuple[str, ...]:
        active = {
            sym
            for col_idx, sym in enumerate(sorted_symbols)
            if bool(tradable_arr[row_idx, col_idx])
        }
        if not active:
            return ()
        pos = bisect_right(snapshot_times, bar_ms_val) - 1
        if pos >= 0:
            ordered = [sym for sym in snapshot_members[pos] if sym in active]
            if len(ordered) == len(active):
                return tuple(ordered)
        return tuple(sorted(active))

    summary = UniverseSummary(
        start_utc=_format_utc_ms(output_grid[0]),
        end_utc=_format_utc_ms(output_grid[-1]),
        frequency=resolved_cfg.frequency,
        enter_rank=resolved_cfg.enter_rank,
        exit_rank=resolved_cfg.exit_rank,
        min_listing_days=resolved_cfg.min_listing_days,
        volume_lookback_days=resolved_cfg.volume_lookback_days,
        delisting_lead_hours=resolved_cfg.delisting_lead_hours,
        decision_bar_count=len(output_grid),
        rebalance_count=len(output_snapshots),
        total_store_symbols=len(sorted_symbols),
        excluded_contract_count=len(excluded_contracts),
        excluded_by_reason=excluded_by_reason,
        unique_member_count=len(unique_members),
        min_member_count=int(populated_bar_counts.min()) if len(populated_bar_counts) > 0 else 0,
        max_member_count=int(populated_bar_counts.max()) if len(populated_bar_counts) > 0 else 0,
        mean_member_count=(
            float(populated_bar_counts.mean()) if len(populated_bar_counts) > 0 else 0.0
        ),
        mean_rebalance_turnover=(
            sum(output_transition_turnovers) / len(output_transition_turnovers)
            if output_transition_turnovers
            else 0.0
        ),
        max_rebalance_turnover=(
            max(output_transition_turnovers) if output_transition_turnovers else 0.0
        ),
        total_entries=total_entries,
        total_exits=total_exits,
        rank_exit_count=rank_exit_count,
        delisting_exit_count=delisting_exit_count,
        halt_exit_count=halt_exit_count,
        force_flatten_event_count=force_flatten_event_count,
        initial_members=_ordered_active_at(output_grid[0], 0),
        final_members=_ordered_active_at(output_grid[-1], len(output_grid) - 1),
    )

    return UniverseResult(
        config=resolved_cfg,
        tradable_mask=tradable_mask,
        force_flatten_mask=force_flatten_mask,
        snapshots=tuple(output_snapshots),
        events=tuple(output_events),
        excluded_contracts=excluded_contracts,
        summary=summary,
        _snapshot_times=snapshot_times,
        _snapshot_members=snapshot_members,
    )


def build_dynamic_universe_from_bars(
    bars_by_symbol: Mapping[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]],
    contract_specs: Mapping[str, ContractSpec | Sequence[ContractSpec]],
    config: UniverseConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> UniverseResult:
    """Build a strictly causal dynamic Universe directly from in-memory 1h bar arrays & specs."""
    resolved_cfg = config if config is not None else UniverseConfig()
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise ValueError("start_ms must not exceed end_ms")

    histories: dict[str, _SymbolVolumeHistory] = {}
    for raw_sym, (bars_arr, qvol_arr) in bars_by_symbol.items():
        if bars_arr.size == 0:
            continue
        sym = raw_sym.strip().upper()
        if end_ms is not None:
            mask = bars_arr <= end_ms
            bars_slice = bars_arr[mask]
            qvol_slice = qvol_arr[mask]
        else:
            bars_slice = bars_arr
            qvol_slice = qvol_arr
        if bars_slice.size == 0:
            continue
        prefix = np.empty(len(qvol_slice) + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(qvol_slice, out=prefix[1:])
        histories[sym] = _SymbolVolumeHistory(
            symbol=sym,
            decision_bars_ms=bars_slice,
            prefix_quote_volume=prefix,
        )

    meta_versions: dict[str, tuple[_ContractMetaVersion, ...]] = {}
    for raw_sym, spec_or_seq in contract_specs.items():
        sym = raw_sym.strip().upper()
        specs_list = [spec_or_seq] if isinstance(spec_or_seq, ContractSpec) else list(spec_or_seq)
        versions = [
            _ContractMetaVersion(
                contract_type=sp.contract_type.upper(),
                status=sp.status.upper(),
                base_asset=sp.base_asset.upper(),
                quote_asset=sp.quote_asset.upper(),
                margin_asset=sp.margin_asset.upper(),
                onboard_date_ms=sp.onboard_date_ms,
                delivery_date_ms=sp.delivery_date_ms,
                synced_at_ms=int(sp.synced_at_ms),
            )
            for sp in specs_list
        ]
        if versions:
            meta_versions[sym] = tuple(sorted(versions, key=lambda v: v.synced_at_ms))

    return _build_dynamic_universe_core(
        histories=histories,
        meta_versions=meta_versions,
        config=resolved_cfg,
        start_ms=start_ms,
        end_ms=end_ms,
    )


def build_dynamic_universe(
    store: ParquetMarketStore,
    config: UniverseConfig | None = None,
    *,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> UniverseResult:
    """Build a strictly causal dynamic Universe from a validated ParquetMarketStore."""
    resolved_cfg = config if config is not None else UniverseConfig()
    start_ms = to_utc_ms(ensure_utc(start_utc)) if start_utc is not None else None
    end_ms = to_utc_ms(ensure_utc(end_utc)) if end_utc is not None else None
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise ValueError("start_utc must not exceed end_utc")

    store_symbols = store.list_symbols()
    if not store_symbols:
        raise DataError(f"No committed 1-hour bars found in store {store.root_dir}")

    meta_versions = _load_contract_versions(store)

    histories: dict[str, _SymbolVolumeHistory] = {}
    for symbol in store_symbols:
        frame = store.read_bars_1h(
            symbol,
            end_decision_bar_ms=end_ms,
            columns=("decision_bar_ms", "quote_volume"),
        )
        if frame.empty:
            continue
        bars_arr = frame["decision_bar_ms"].to_numpy(dtype=np.int64, copy=True)
        qvol_arr = frame["quote_volume"].to_numpy(dtype=np.float64, copy=True)
        prefix = np.empty(len(qvol_arr) + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(qvol_arr, out=prefix[1:])
        histories[symbol] = _SymbolVolumeHistory(
            symbol=symbol,
            decision_bars_ms=bars_arr,
            prefix_quote_volume=prefix,
        )

    if not histories:
        raise DataError(
            f"No committed 1-hour bars available at or before requested end in {store.root_dir}"
        )

    return _build_dynamic_universe_core(
        histories=histories,
        meta_versions=meta_versions,
        config=resolved_cfg,
        start_ms=start_ms,
        end_ms=end_ms,
    )
