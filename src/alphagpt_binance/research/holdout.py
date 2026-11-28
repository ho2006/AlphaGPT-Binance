"""Sealed Holdout access guard, calendar bounds, and one-shot protocol fingerprint ledger."""

from __future__ import annotations

import calendar
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from alphagpt_binance.data.models import HOUR_MS, DataError
from alphagpt_binance.data.store import (
    ParquetMarketStore,
    commit_pending_files,
    rollback_pending_files,
    write_temp_json,
)
from alphagpt_binance.runtime.clock import Clock, SystemClock, ensure_utc, to_utc_ms

HoldoutMode = Literal["sealed_development", "final_holdout_unlock"]
HOLDOUT_LEDGER_SCHEMA_VERSION: int = 1


class ResearchError(RuntimeError):
    """Base error for offline research, Purged Walk-Forward, and validation workflows."""


class SealedHoldoutViolationError(ResearchError):
    """Raised when standard research attempts to read/evaluate Sealed Holdout or re-unlock it."""


def format_utc_ms(epoch_ms: int) -> str:
    """Format UTC epoch milliseconds as canonical ISO-8601 string with trailing `Z`."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=UTC).isoformat().replace("+00:00", "Z")


def add_utc_months(dt: datetime, months: int) -> datetime:
    """Shift a UTC datetime by an exact signed number of calendar months."""
    utc_dt = ensure_utc(dt)
    total_months = utc_dt.year * 12 + (utc_dt.month - 1) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = calendar.monthrange(target_year, target_month)[1]
    target_day = min(utc_dt.day, max_day)
    return datetime(
        target_year,
        target_month,
        target_day,
        utc_dt.hour,
        utc_dt.minute,
        utc_dt.second,
        utc_dt.microsecond,
        tzinfo=UTC,
    )


def _floor_hour_ms(epoch_ms: int) -> int:
    return (epoch_ms // HOUR_MS) * HOUR_MS


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_store_contents(store: ParquetMarketStore) -> list[dict[str, Any]]:
    """Hash committed Parquet and metadata files inside the store for tamper-evident audits."""
    entries: list[dict[str, Any]] = []
    root = store.root_dir
    for sub in (store.bars_dir, store.funding_dir, store.metadata_dir):
        if not sub.exists():
            continue
        for file_path in sorted(sub.rglob("*")):
            if not file_path.is_file():
                continue
            # Exclude the holdout ledger itself so recording consumption never mutates dataset_hash.
            if file_path.name == "sealed_holdout_ledger.json" or ".tmp." in file_path.name:
                continue
            rel = file_path.relative_to(root).as_posix()
            entries.append(
                {
                    "path": rel,
                    "size": file_path.stat().st_size,
                    "sha256": _sha256_file(file_path),
                }
            )
    return entries


@dataclass(frozen=True, slots=True)
class SealedHoldoutPolicy:
    """Policy governing Sealed Holdout isolation and explicit one-shot final verification."""

    holdout_months: int = 6
    allow_final_unlock: bool = False
    registry_path: Path | None = None

    def __post_init__(self) -> None:
        if self.holdout_months < 1:
            raise ValueError(f"holdout_months must be >= 1, got {self.holdout_months}")
        if self.registry_path is not None:
            object.__setattr__(self, "registry_path", Path(self.registry_path))

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout_months": self.holdout_months,
            "allow_final_unlock": self.allow_final_unlock,
            "registry_path": str(self.registry_path) if self.registry_path is not None else None,
        }


@dataclass(frozen=True, slots=True)
class HoldoutBounds:
    """Resolved dataset span and Sealed Holdout boundary timestamps (UTC epoch ms)."""

    store_start_ms: int
    store_end_ms: int
    dev_end_ms: int
    holdout_start_ms: int
    holdout_end_ms: int
    holdout_months: int

    @property
    def store_start_utc(self) -> str:
        return format_utc_ms(self.store_start_ms)

    @property
    def store_end_utc(self) -> str:
        return format_utc_ms(self.store_end_ms)

    @property
    def dev_end_utc(self) -> str:
        return format_utc_ms(self.dev_end_ms)

    @property
    def holdout_start_utc(self) -> str:
        return format_utc_ms(self.holdout_start_ms)

    @property
    def holdout_end_utc(self) -> str:
        return format_utc_ms(self.holdout_end_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_start_ms": self.store_start_ms,
            "store_start_utc": self.store_start_utc,
            "store_end_ms": self.store_end_ms,
            "store_end_utc": self.store_end_utc,
            "dev_end_ms": self.dev_end_ms,
            "dev_end_utc": self.dev_end_utc,
            "holdout_start_ms": self.holdout_start_ms,
            "holdout_start_utc": self.holdout_start_utc,
            "holdout_end_ms": self.holdout_end_ms,
            "holdout_end_utc": self.holdout_end_utc,
            "holdout_months": self.holdout_months,
        }


@dataclass(frozen=True, slots=True)
class ProtocolFingerprint:
    """Cryptographic fingerprint tying dataset bounds, config, and Factor expressions together."""

    mode: HoldoutMode
    dataset_hash: str
    config_hash: str
    protocol_hash: str
    store_root: str
    holdout_start_utc: str
    holdout_end_utc: str
    executed_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HoldoutGuardedStore(ParquetMarketStore):
    """Read-only ParquetMarketStore wrapper that physically blocks Sealed Holdout reads."""

    def __init__(self, inner: ParquetMarketStore, *, max_allowed_bar_ms: int) -> None:
        super().__init__(inner.root_dir)
        self._inner = inner
        self._max_allowed_bar_ms = int(max_allowed_bar_ms)

    @property
    def max_allowed_bar_ms(self) -> int:
        return self._max_allowed_bar_ms

    def transaction(self) -> Any:
        """Forbid mutating a store through a Sealed Holdout read-only guard."""
        raise SealedHoldoutViolationError(
            "HoldoutGuardedStore is strictly read-only; mutations are forbidden."
        )

    def read_bars_1h(
        self,
        symbol: str,
        *,
        start_open_ms: int | None = None,
        end_decision_bar_ms: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if start_open_ms is not None and (start_open_ms + HOUR_MS) > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked read_bars_1h({symbol!r}) starting at "
                f"{format_utc_ms(start_open_ms + HOUR_MS)} beyond dev ceiling "
                f"{format_utc_ms(self._max_allowed_bar_ms)}."
            )
        if end_decision_bar_ms is not None and end_decision_bar_ms > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked read_bars_1h({symbol!r}) up to "
                f"{format_utc_ms(end_decision_bar_ms)} (dev ceiling is "
                f"{format_utc_ms(self._max_allowed_bar_ms)})."
            )
        effective_end = (
            self._max_allowed_bar_ms
            if end_decision_bar_ms is None
            else min(end_decision_bar_ms, self._max_allowed_bar_ms)
        )
        return self._inner.read_bars_1h(
            symbol,
            start_open_ms=start_open_ms,
            end_decision_bar_ms=effective_end,
            columns=columns,
        )

    def read_funding_rates(
        self,
        symbol: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        if start_ms is not None and start_ms > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked read_funding_rates({symbol!r}) starting at "
                f"{format_utc_ms(start_ms)} beyond dev ceiling "
                f"{format_utc_ms(self._max_allowed_bar_ms)}."
            )
        if end_ms is not None and end_ms > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked read_funding_rates({symbol!r}) up to "
                f"{format_utc_ms(end_ms)} (dev ceiling is "
                f"{format_utc_ms(self._max_allowed_bar_ms)})."
            )
        effective_end = (
            self._max_allowed_bar_ms if end_ms is None else min(end_ms, self._max_allowed_bar_ms)
        )
        return self._inner.read_funding_rates(
            symbol,
            start_ms=start_ms,
            end_ms=effective_end,
        )

    def read_bars_partition(self, symbol: str, year_month: str) -> pd.DataFrame:
        frame = self._inner.read_bars_partition(symbol, year_month)
        if not frame.empty and int(frame["decision_bar_ms"].max()) > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked partition read {symbol!r}/{year_month} "
                f"beyond {format_utc_ms(self._max_allowed_bar_ms)}."
            )
        return frame

    def read_funding_partition(self, symbol: str, year_month: str) -> pd.DataFrame:
        frame = self._inner.read_funding_partition(symbol, year_month)
        if not frame.empty and int(frame["funding_time_ms"].max()) > self._max_allowed_bar_ms:
            raise SealedHoldoutViolationError(
                f"Sealed Holdout guard blocked funding partition read {symbol!r}/{year_month} "
                f"beyond {format_utc_ms(self._max_allowed_bar_ms)}."
            )
        return frame

    def latest_decision_bar_ms(self, symbol: str) -> int | None:
        latest = self._inner.latest_decision_bar_ms(symbol)
        if latest is None:
            return None
        return min(latest, self._max_allowed_bar_ms)


class SealedHoldoutGuard:
    """Enforces Sealed Holdout exclusion in development and one-shot recording on final unlock."""

    def __init__(self, policy: SealedHoldoutPolicy | None = None) -> None:
        self._policy = policy if policy is not None else SealedHoldoutPolicy()

    @property
    def policy(self) -> SealedHoldoutPolicy:
        return self._policy

    def inspect_bounds(self, store: ParquetMarketStore) -> HoldoutBounds:
        """Compute dataset span and Sealed Holdout bounds using partition timestamp headers only."""
        symbols = store.list_symbols()
        if not symbols:
            raise DataError(f"No committed contracts found in store {store.root_dir}")

        min_open_ms: int | None = None
        max_bar_ms: int | None = None
        for sym in symbols:
            first_open = store.earliest_open_ms(sym)
            last_bar = store.latest_decision_bar_ms(sym)
            if first_open is not None:
                min_open_ms = first_open if min_open_ms is None else min(min_open_ms, first_open)
            if last_bar is not None:
                max_bar_ms = last_bar if max_bar_ms is None else max(max_bar_ms, last_bar)

        if min_open_ms is None or max_bar_ms is None:
            raise DataError(f"No committed 1-hour bars found in store {store.root_dir}")

        store_start_ms = min_open_ms + HOUR_MS
        store_end_ms = max_bar_ms
        end_dt = datetime.fromtimestamp(store_end_ms / 1000, tz=UTC)
        holdout_start_dt = add_utc_months(end_dt, -self._policy.holdout_months)
        holdout_start_ms = _floor_hour_ms(to_utc_ms(holdout_start_dt))
        dev_end_ms = holdout_start_ms - HOUR_MS

        if dev_end_ms < store_start_ms:
            raise SealedHoldoutViolationError(
                f"Dataset span [{format_utc_ms(store_start_ms)} .. {format_utc_ms(store_end_ms)}] "
                f"is shorter than the reserved {self._policy.holdout_months}-month Sealed Holdout."
            )

        return HoldoutBounds(
            store_start_ms=store_start_ms,
            store_end_ms=store_end_ms,
            dev_end_ms=dev_end_ms,
            holdout_start_ms=holdout_start_ms,
            holdout_end_ms=store_end_ms,
            holdout_months=self._policy.holdout_months,
        )

    def resolve_window(
        self,
        bounds: HoldoutBounds,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> tuple[datetime | None, datetime]:
        """Validate requested research bounds against the active Sealed Holdout policy."""
        norm_start = ensure_utc(start_utc) if start_utc is not None else None
        norm_end = ensure_utc(end_utc) if end_utc is not None else None

        if norm_start is not None and norm_end is not None and norm_start > norm_end:
            raise ValueError("start_utc must not exceed end_utc")

        if not self._policy.allow_final_unlock:
            if norm_start is not None and to_utc_ms(norm_start) >= bounds.holdout_start_ms:
                raise SealedHoldoutViolationError(
                    f"Sealed Holdout guard rejected start_utc={norm_start.isoformat()} inside "
                    f"reserved holdout window starting at {bounds.holdout_start_utc}."
                )
            if norm_end is not None and to_utc_ms(norm_end) >= bounds.holdout_start_ms:
                raise SealedHoldoutViolationError(
                    f"Sealed Holdout guard rejected end_utc={norm_end.isoformat()} overlapping "
                    f"reserved holdout window [{bounds.holdout_start_utc} .. "
                    f"{bounds.holdout_end_utc}]. Unlock explicitly only for one-shot final "
                    "validation."
                )
            effective_end_ms = (
                bounds.dev_end_ms
                if norm_end is None
                else min(to_utc_ms(norm_end), bounds.dev_end_ms)
            )
            return norm_start, datetime.fromtimestamp(effective_end_ms / 1000, tz=UTC)

        effective_end_ms = (
            bounds.holdout_end_ms
            if norm_end is None
            else min(to_utc_ms(norm_end), bounds.holdout_end_ms)
        )
        return norm_start, datetime.fromtimestamp(effective_end_ms / 1000, tz=UTC)

    def guard_store(self, store: ParquetMarketStore, bounds: HoldoutBounds) -> ParquetMarketStore:
        """Return a holdout-guarded store in development mode, or the unwrapped store on unlock."""
        if self._policy.allow_final_unlock:
            return store
        return HoldoutGuardedStore(store, max_allowed_bar_ms=bounds.dev_end_ms)

    def build_protocol_fingerprint(
        self,
        *,
        store: ParquetMarketStore,
        bounds: HoldoutBounds,
        config_payload: dict[str, Any],
        factor_expressions: Sequence[str],
        clock: Clock | None = None,
    ) -> ProtocolFingerprint:
        """Build deterministic SHA-256 dataset, config, and combined protocol fingerprints."""
        active_clock = clock if clock is not None else SystemClock()
        symbols = store.list_symbols()
        symbol_spans = [
            {
                "symbol": sym,
                "earliest_open_ms": store.earliest_open_ms(sym),
                "latest_decision_bar_ms": store.latest_decision_bar_ms(sym),
            }
            for sym in symbols
        ]
        manifest = store.read_manifest()
        dataset_descriptor = {
            "bounds": bounds.to_dict(),
            "symbols": symbol_spans,
            "manifest": manifest,
            "files": _hash_store_contents(store),
        }
        dataset_hash = _sha256_json(dataset_descriptor)

        config_descriptor = {
            "config": config_payload,
            "factor_expressions": list(factor_expressions),
            "holdout_policy": {
                "holdout_months": self._policy.holdout_months,
                "allow_final_unlock": self._policy.allow_final_unlock,
            },
        }
        config_hash = _sha256_json(config_descriptor)

        mode: HoldoutMode = (
            "final_holdout_unlock" if self._policy.allow_final_unlock else "sealed_development"
        )
        protocol_hash = _sha256_json(
            {
                "mode": mode,
                "dataset_hash": dataset_hash,
                "config_hash": config_hash,
            }
        )
        executed_at = active_clock.now_utc().isoformat().replace("+00:00", "Z")
        return ProtocolFingerprint(
            mode=mode,
            dataset_hash=dataset_hash,
            config_hash=config_hash,
            protocol_hash=protocol_hash,
            store_root=str(store.root_dir.resolve()),
            holdout_start_utc=bounds.holdout_start_utc,
            holdout_end_utc=bounds.holdout_end_utc,
            executed_at_utc=executed_at,
        )

    def _registry_targets(
        self,
        *,
        store: ParquetMarketStore | None = None,
        registry_path: Path | None = None,
    ) -> tuple[Path, ...]:
        """Resolve all ledgers to enforce/record (always including the canonical store ledger)."""
        targets: list[Path] = []
        if store is not None:
            targets.append(store.metadata_dir / "sealed_holdout_ledger.json")
        explicit = registry_path if registry_path is not None else self._policy.registry_path
        if explicit is not None:
            resolved = Path(explicit)
            if all(t.resolve() != resolved.resolve() for t in targets):
                targets.append(resolved)
        if not targets:
            raise SealedHoldoutViolationError(
                "Sealed Holdout final unlock requires a store or concrete registry_path to "
                "record one-shot consumption."
            )
        return tuple(targets)

    def default_registry_path(self, store: ParquetMarketStore) -> Path:
        """Resolve the canonical one-shot Sealed Holdout consumption ledger path."""
        return store.metadata_dir / "sealed_holdout_ledger.json"

    def verify_not_consumed(
        self,
        fingerprint: ProtocolFingerprint,
        *,
        store: ParquetMarketStore | None = None,
        registry_path: Path | None = None,
    ) -> None:
        """Raise SealedHoldoutViolationError if this dataset/holdout window was already consumed."""
        if not self._policy.allow_final_unlock:
            raise SealedHoldoutViolationError(
                "Cannot consume Sealed Holdout without allow_final_unlock=True."
            )

        for target in self._registry_targets(store=store, registry_path=registry_path):
            if not target.exists():
                continue
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("consumptions"), list):
                continue
            for rec in raw["consumptions"]:
                if not isinstance(rec, dict):
                    continue
                if (
                    rec.get("dataset_hash") == fingerprint.dataset_hash
                    and rec.get("holdout_start_utc") == fingerprint.holdout_start_utc
                    and rec.get("holdout_end_utc") == fingerprint.holdout_end_utc
                ):
                    raise SealedHoldoutViolationError(
                        "Sealed Holdout has already been consumed for this dataset and window "
                        f"[{fingerprint.holdout_start_utc} .. {fingerprint.holdout_end_utc}] "
                        f"(prior protocol_hash={rec.get('protocol_hash')}, "
                        f"executed_at={rec.get('executed_at_utc')}, ledger={target})."
                    )

    def consume_final_unlock(
        self,
        fingerprint: ProtocolFingerprint,
        *,
        store: ParquetMarketStore | None = None,
        registry_path: Path | None = None,
    ) -> Path:
        """Enforce one-shot Sealed Holdout execution and atomically persist its fingerprint."""
        self.verify_not_consumed(fingerprint, store=store, registry_path=registry_path)
        targets = self._registry_targets(store=store, registry_path=registry_path)

        pending: list[tuple[Path, Path]] = []
        try:
            for target in targets:
                existing_records: list[dict[str, Any]] = []
                if target.exists():
                    raw = json.loads(target.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("consumptions"), list):
                        existing_records = [
                            item for item in raw["consumptions"] if isinstance(item, dict)
                        ]
                updated_payload = {
                    "schema_version": HOLDOUT_LEDGER_SCHEMA_VERSION,
                    "consumptions": [*existing_records, fingerprint.to_dict()],
                }
                pending.append((write_temp_json(updated_payload, target), target))
            commit_pending_files(pending)
        except Exception:
            rollback_pending_files(pending)
            raise
        return targets[-1]
