"""Local WAL-mode SQLite audit ledger for Dry-Run Mode, Canary Mode, and Live Mode."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, cast

from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    ExecutionError,
    FillReason,
    FillRecord,
    FundingEvent,
    OrderSide,
    PositionSnapshot,
)
from alphagpt_binance.portfolio.config import FactorPortfolioConfig
from alphagpt_binance.portfolio.construction import BarAttribution

LEDGER_SCHEMA_VERSION: int = 1
RuntimeMode = Literal["dry-run", "canary", "live"]


def _format_utc_ms(epoch_ms: int) -> str:
    if epoch_ms <= 0:
        return "none"
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class RuntimeLedgerState:
    """Persisted singleton runtime state stored in SQLite for restart continuity."""

    schema_version: int
    mode: RuntimeMode
    portfolio_name: str
    portfolio_config_json: str
    initial_equity: float
    wallet_balance: float
    peak_equity: float
    prev_equity: float
    last_decision_bar_ms: int
    in_progress_decision_bar_ms: int | None
    liquidated: bool
    liquidation_count: int
    liquidation_clearance: float
    cumulative_fees: float
    cumulative_slippage_cost: float
    cumulative_funding_pnl: float
    cumulative_realized_pnl: float
    last_vol_scale: float
    last_dd_scale: float
    kill_switch_active: bool
    kill_switch_reason: str | None
    kill_switch_triggered_at_ms: int | None
    kill_switch_details: Mapping[str, Any]
    engine_state: Mapping[str, Any]
    lagged_returns: tuple[float, ...]
    updated_at_ms: int

    def load_portfolio_config(self) -> FactorPortfolioConfig:
        """Deserialize the persisted FactorPortfolioConfig."""
        return FactorPortfolioConfig.from_json(self.portfolio_config_json)


@dataclass(frozen=True, slots=True)
class EquitySnapshotRecord:
    """Persisted per-Decision-Bar account and activity snapshot."""

    decision_bar_ms: int
    wallet_balance: float
    unrealized_pnl: float
    equity: float
    maintenance_margin: float
    margin_ratio: float
    gross_notional: float
    net_notional: float
    gross_leverage: float
    net_exposure: float
    peak_equity: float
    drawdown: float
    vol_scale: float
    drawdown_scale: float
    kill_switch_triggered: bool
    liquidated: bool
    liquidation_count: int
    cumulative_fees: float
    cumulative_slippage_cost: float
    cumulative_funding_pnl: float
    cumulative_realized_pnl: float
    rebalanced: bool
    fill_count: int
    bar_fees: float
    bar_slippage_cost: float
    bar_funding_pnl: float
    bar_turnover: float
    recorded_at_ms: int


@dataclass(frozen=True, slots=True)
class AttributionRecord:
    """Persisted per-Decision-Bar per-contract per-Factor attribution entry."""

    decision_bar_ms: int
    symbol: str
    factor_name: str
    score_contribution: float
    exposure_contribution: float
    composite_score: float | None
    target_exposure: float
    macro_offset_exposure: float


@dataclass(frozen=True, slots=True)
class RebalanceJournalEntry:
    """Persisted rebalance journal row supporting crash-safe mid-rebalance recovery."""

    decision_bar_ms: int
    status: str
    target_exposures: Mapping[str, float]
    started_at_ms: int
    completed_at_ms: int | None


@dataclass(frozen=True, slots=True)
class StatusPositionSummary:
    """Open contract position summary displayed by `status`."""

    symbol: str
    quantity: float
    entry_price: float
    mark_price: float
    notional: float
    exposure_fraction: float
    unrealized_pnl: float
    maintenance_margin: float


@dataclass(frozen=True, slots=True)
class FactorAttributionSummary:
    """Aggregated latest Decision Bar attribution summary for one Factor."""

    factor_name: str
    net_exposure_contribution: float
    gross_exposure_contribution: float
    contract_contributions: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class RuntimeStatusSnapshot:
    """Structured operational status read strictly from the local SQLite audit ledger."""

    ledger_path: str
    mode: RuntimeMode
    portfolio_name: str
    last_decision_bar_ms: int
    last_decision_bar_utc: str
    in_progress_decision_bar_ms: int | None
    initial_equity: float
    wallet_balance: float
    unrealized_pnl: float
    equity: float
    total_return: float
    peak_equity: float
    drawdown: float
    drawdown_half_threshold: float
    drawdown_kill_threshold: float
    drawdown_headroom_to_half: float
    drawdown_headroom_to_kill: float
    gross_notional: float
    net_notional: float
    gross_leverage: float
    net_exposure: float
    maintenance_margin: float
    margin_ratio: float
    cumulative_funding_pnl: float
    cumulative_fees: float
    cumulative_slippage_cost: float
    cumulative_realized_pnl: float
    liquidated: bool
    liquidation_count: int
    kill_switch_active: bool
    kill_switch_reason: str | None
    kill_switch_triggered_at_ms: int | None
    positions: tuple[StatusPositionSummary, ...]
    factor_attribution: Mapping[str, FactorAttributionSummary]
    recent_fills: tuple[FillRecord, ...]
    total_fill_count: int
    total_funding_event_count: int
    total_decision_bars: int
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize status snapshot to a JSON-ready dictionary."""
        return {
            "ledger_path": self.ledger_path,
            "mode": self.mode,
            "portfolio_name": self.portfolio_name,
            "last_decision_bar_ms": self.last_decision_bar_ms,
            "last_decision_bar_utc": self.last_decision_bar_utc,
            "in_progress_decision_bar_ms": self.in_progress_decision_bar_ms,
            "initial_equity": self.initial_equity,
            "wallet_balance": self.wallet_balance,
            "unrealized_pnl": self.unrealized_pnl,
            "equity": self.equity,
            "total_return": self.total_return,
            "peak_equity": self.peak_equity,
            "drawdown": self.drawdown,
            "drawdown_half_threshold": self.drawdown_half_threshold,
            "drawdown_kill_threshold": self.drawdown_kill_threshold,
            "drawdown_headroom_to_half": self.drawdown_headroom_to_half,
            "drawdown_headroom_to_kill": self.drawdown_headroom_to_kill,
            "gross_notional": self.gross_notional,
            "net_notional": self.net_notional,
            "gross_leverage": self.gross_leverage,
            "net_exposure": self.net_exposure,
            "maintenance_margin": self.maintenance_margin,
            "margin_ratio": self.margin_ratio if math.isfinite(self.margin_ratio) else None,
            "cumulative_funding_pnl": self.cumulative_funding_pnl,
            "cumulative_fees": self.cumulative_fees,
            "cumulative_slippage_cost": self.cumulative_slippage_cost,
            "cumulative_realized_pnl": self.cumulative_realized_pnl,
            "liquidated": self.liquidated,
            "liquidation_count": self.liquidation_count,
            "kill_switch_active": self.kill_switch_active,
            "kill_switch_reason": self.kill_switch_reason,
            "kill_switch_triggered_at_ms": self.kill_switch_triggered_at_ms,
            "positions": [
                {
                    "symbol": p.symbol,
                    "quantity": p.quantity,
                    "entry_price": p.entry_price,
                    "mark_price": p.mark_price,
                    "notional": p.notional,
                    "exposure_fraction": p.exposure_fraction,
                    "unrealized_pnl": p.unrealized_pnl,
                    "maintenance_margin": p.maintenance_margin,
                }
                for p in self.positions
            ],
            "factor_attribution": {
                fname: {
                    "net_exposure_contribution": summary.net_exposure_contribution,
                    "gross_exposure_contribution": summary.gross_exposure_contribution,
                    "contract_contributions": dict(summary.contract_contributions),
                }
                for fname, summary in self.factor_attribution.items()
            },
            "recent_fills": [
                {
                    "decision_bar_ms": f.decision_bar_ms,
                    "decision_bar_utc": _format_utc_ms(f.decision_bar_ms),
                    "symbol": f.symbol,
                    "side": f.side,
                    "quantity": f.quantity,
                    "signed_quantity": f.signed_quantity,
                    "reference_price": f.reference_price,
                    "execution_price": f.execution_price,
                    "notional": f.notional,
                    "fee": f.fee,
                    "slippage_cost": f.slippage_cost,
                    "realized_pnl": f.realized_pnl,
                    "reduce_only": f.reduce_only,
                    "reason": f.reason,
                }
                for f in self.recent_fills
            ],
            "total_fill_count": self.total_fill_count,
            "total_funding_event_count": self.total_funding_event_count,
            "total_decision_bars": self.total_decision_bars,
            "updated_at_ms": self.updated_at_ms,
        }

    def format_text_report(self) -> str:
        """Render a concise operator status report using canonical domain vocabulary."""
        ks_label = (
            f"ACTIVE ({self.kill_switch_reason or 'triggered'})"
            if self.kill_switch_active
            else "inactive"
        )
        lines: list[str] = [
            f"AlphaGPT-Binance Status | mode={self.mode} | Factor Portfolio={self.portfolio_name}",
            f"Ledger: {self.ledger_path} | Last Decision Bar: {self.last_decision_bar_utc} "
            f"({self.total_decision_bars} bars)",
            (
                f"Equity: {self.equity:,.2f} USDT (return {self.total_return * 100.0:+.2f}%) | "
                f"Wallet: {self.wallet_balance:,.2f} | uPnL: {self.unrealized_pnl:+,.2f}"
            ),
            (
                f"Peak Equity: {self.peak_equity:,.2f} | Drawdown: {self.drawdown * 100.0:.2f}% | "
                f"Headroom -> half({self.drawdown_half_threshold * 100.0:.0f}%): "
                f"{self.drawdown_headroom_to_half * 100.0:.2f}% | "
                f"Kill-Switch({self.drawdown_kill_threshold * 100.0:.0f}%): "
                f"{self.drawdown_headroom_to_kill * 100.0:.2f}%"
            ),
            (
                f"Gross Leverage: {self.gross_leverage:.3f}x | "
                f"Net Exposure: {self.net_exposure:+.3f}x | "
                f"Kill-Switch: {ks_label}"
            ),
            (
                f"Cumulative Funding Settlement: {self.cumulative_funding_pnl:+,.4f} USDT | "
                f"Fees: {self.cumulative_fees:,.4f} | "
                f"Slippage: {self.cumulative_slippage_cost:,.4f} | "
                f"Realized PnL: {self.cumulative_realized_pnl:+,.4f}"
            ),
        ]

        lines.append(f"Open Positions ({len(self.positions)}):")
        if not self.positions:
            lines.append("  (flat)")
        else:
            for pos in self.positions:
                lines.append(
                    f"  {pos.symbol:<10} qty={pos.quantity:+.6f} entry={pos.entry_price:.4f} "
                    f"mark={pos.mark_price:.4f} notional={pos.notional:+,.2f} "
                    f"exp={pos.exposure_fraction:+.3f}x uPnL={pos.unrealized_pnl:+,.2f}"
                )

        lines.append(f"Factor Attribution ({len(self.factor_attribution)} Factors):")
        if not self.factor_attribution:
            lines.append("  (none recorded)")
        else:
            for fname, summary in self.factor_attribution.items():
                lines.append(
                    f"  {fname:<28} gross={summary.gross_exposure_contribution:.4f}x "
                    f"net={summary.net_exposure_contribution:+.4f}x"
                )

        lines.append(
            f"Recent Fills ({len(self.recent_fills)} shown / {self.total_fill_count} total):"
        )
        if not self.recent_fills:
            lines.append("  (none)")
        else:
            for fill in self.recent_fills:
                lines.append(
                    f"  {_format_utc_ms(fill.decision_bar_ms)} {fill.symbol:<10} "
                    f"{fill.side:<4} qty={fill.quantity:.6f} px={fill.execution_price:.4f} "
                    f"notional={fill.notional:,.2f} fee={fill.fee:.4f} reason={fill.reason}"
                )
        return "\n".join(lines) + "\n"


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runtime_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    schema_version INTEGER NOT NULL,
    mode TEXT NOT NULL,
    portfolio_name TEXT NOT NULL,
    portfolio_config_json TEXT NOT NULL,
    initial_equity REAL NOT NULL,
    wallet_balance REAL NOT NULL,
    peak_equity REAL NOT NULL,
    prev_equity REAL NOT NULL,
    last_decision_bar_ms INTEGER NOT NULL DEFAULT 0,
    in_progress_decision_bar_ms INTEGER,
    liquidated INTEGER NOT NULL DEFAULT 0,
    liquidation_count INTEGER NOT NULL DEFAULT 0,
    liquidation_clearance REAL NOT NULL DEFAULT 0.0,
    cumulative_fees REAL NOT NULL DEFAULT 0.0,
    cumulative_slippage_cost REAL NOT NULL DEFAULT 0.0,
    cumulative_funding_pnl REAL NOT NULL DEFAULT 0.0,
    cumulative_realized_pnl REAL NOT NULL DEFAULT 0.0,
    last_vol_scale REAL NOT NULL DEFAULT 1.0,
    last_dd_scale REAL NOT NULL DEFAULT 1.0,
    kill_switch_active INTEGER NOT NULL DEFAULT 0,
    kill_switch_reason TEXT,
    kill_switch_triggered_at_ms INTEGER,
    kill_switch_details_json TEXT NOT NULL DEFAULT '{}',
    carried_attribution_json TEXT NOT NULL DEFAULT '{}',
    lagged_returns_json TEXT NOT NULL DEFAULT '[]',
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY,
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    mark_price REAL NOT NULL,
    notional REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    maintenance_margin REAL NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_bar_ms INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity REAL NOT NULL,
    signed_quantity REAL NOT NULL,
    reference_price REAL NOT NULL,
    execution_price REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    reduce_only INTEGER NOT NULL,
    reason TEXT NOT NULL,
    exchange_order_id TEXT,
    client_order_id TEXT,
    recorded_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_decision_bar ON fills(decision_bar_ms DESC, id DESC);

CREATE TABLE IF NOT EXISTS funding_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_bar_ms INTEGER NOT NULL,
    funding_time_ms INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    position_quantity REAL NOT NULL,
    mark_price REAL NOT NULL,
    notional REAL NOT NULL,
    funding_rate REAL NOT NULL,
    funding_interval_hours INTEGER NOT NULL,
    cash_flow REAL NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    UNIQUE(symbol, funding_time_ms)
);
CREATE INDEX IF NOT EXISTS idx_funding_time ON funding_events(funding_time_ms DESC);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    decision_bar_ms INTEGER PRIMARY KEY,
    wallet_balance REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    equity REAL NOT NULL,
    maintenance_margin REAL NOT NULL,
    margin_ratio REAL NOT NULL,
    gross_notional REAL NOT NULL,
    net_notional REAL NOT NULL,
    gross_leverage REAL NOT NULL,
    net_exposure REAL NOT NULL,
    peak_equity REAL NOT NULL,
    drawdown REAL NOT NULL,
    vol_scale REAL NOT NULL,
    drawdown_scale REAL NOT NULL,
    kill_switch_triggered INTEGER NOT NULL,
    liquidated INTEGER NOT NULL,
    liquidation_count INTEGER NOT NULL,
    cumulative_fees REAL NOT NULL,
    cumulative_slippage_cost REAL NOT NULL,
    cumulative_funding_pnl REAL NOT NULL,
    cumulative_realized_pnl REAL NOT NULL,
    rebalanced INTEGER NOT NULL,
    fill_count INTEGER NOT NULL,
    bar_fees REAL NOT NULL,
    bar_slippage_cost REAL NOT NULL,
    bar_funding_pnl REAL NOT NULL,
    bar_turnover REAL NOT NULL,
    recorded_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS attribution_snapshots (
    decision_bar_ms INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    factor_name TEXT NOT NULL,
    score_contribution REAL NOT NULL,
    exposure_contribution REAL NOT NULL,
    composite_score REAL,
    target_exposure REAL NOT NULL,
    macro_offset_exposure REAL NOT NULL,
    PRIMARY KEY (decision_bar_ms, symbol, factor_name)
);
CREATE INDEX IF NOT EXISTS idx_attribution_bar ON attribution_snapshots(decision_bar_ms DESC);

CREATE TABLE IF NOT EXISTS rebalance_journal (
    decision_bar_ms INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    target_exposures_json TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    completed_at_ms INTEGER
);
"""


class SQLiteAuditLedger:
    """WAL-mode SQLite audit ledger persisting execution state, fills, funding, and attribution."""

    def __init__(self, path: Path | str, *, read_only: bool = False) -> None:
        self._path = Path(path)
        self._read_only = read_only
        if not read_only:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._path))
        else:
            if not self._path.is_file():
                raise ExecutionError(f"SQLite audit ledger does not exist: {self._path}")
            self._conn = sqlite3.connect(f"file:{self._path.as_posix()}?mode=ro", uri=True)

        self._conn.row_factory = sqlite3.Row
        if not read_only:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            with self._conn:
                self._conn.executescript(_SCHEMA_SQL)

    @property
    def path(self) -> Path:
        return self._path

    def __enter__(self) -> SQLiteAuditLedger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def checkpoint(self) -> None:
        """Flush WAL frames into the main SQLite database file cleanly."""
        if not self._read_only:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()

    def initialize_or_load(
        self,
        *,
        mode: RuntimeMode,
        portfolio_config: FactorPortfolioConfig,
        initial_equity: float,
        now_ms: int,
    ) -> RuntimeLedgerState:
        """Load existing singleton state or atomically initialize a fresh audit ledger."""
        existing = self.load_state()
        if existing is not None:
            if existing.mode != mode:
                raise ExecutionError(
                    f"Ledger {self._path} belongs to mode {existing.mode!r}, "
                    f"cannot open as {mode!r}"
                )
            return existing

        if self._read_only:
            raise ExecutionError(f"Ledger {self._path} is uninitialized")

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runtime_state (
                    id, schema_version, mode, portfolio_name, portfolio_config_json,
                    initial_equity, wallet_balance, peak_equity, prev_equity,
                    last_decision_bar_ms, in_progress_decision_bar_ms,
                    liquidated, liquidation_count, liquidation_clearance,
                    cumulative_fees, cumulative_slippage_cost,
                    cumulative_funding_pnl, cumulative_realized_pnl,
                    last_vol_scale, last_dd_scale,
                    kill_switch_active, kill_switch_reason, kill_switch_triggered_at_ms,
                    kill_switch_details_json, carried_attribution_json, lagged_returns_json,
                    updated_at_ms
                ) VALUES (
                    1, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    0, NULL,
                    0, 0, 0.0,
                    0.0, 0.0,
                    0.0, 0.0,
                    1.0, 1.0,
                    0, NULL, NULL,
                    '{}', '{}', '[]',
                    ?
                )
                """,
                (
                    LEDGER_SCHEMA_VERSION,
                    mode,
                    portfolio_config.name,
                    portfolio_config.to_json(),
                    float(initial_equity),
                    float(initial_equity),
                    float(initial_equity),
                    float(initial_equity),
                    int(now_ms),
                ),
            )
        state = self.load_state()
        if state is None:
            raise ExecutionError(f"Failed to initialize SQLite audit ledger at {self._path}")
        return state

    def load_state(self) -> RuntimeLedgerState | None:
        """Read the singleton runtime state row, or None if uninitialized."""
        row = self._conn.execute("SELECT * FROM runtime_state WHERE id = 1").fetchone()
        if row is None:
            return None
        raw_details = json.loads(str(row["kill_switch_details_json"] or "{}"))
        raw_engine = json.loads(str(row["carried_attribution_json"] or "{}"))
        raw_returns = json.loads(str(row["lagged_returns_json"] or "[]"))
        return RuntimeLedgerState(
            schema_version=int(row["schema_version"]),
            mode=cast(RuntimeMode, str(row["mode"])),
            portfolio_name=str(row["portfolio_name"]),
            portfolio_config_json=str(row["portfolio_config_json"]),
            initial_equity=float(row["initial_equity"]),
            wallet_balance=float(row["wallet_balance"]),
            peak_equity=float(row["peak_equity"]),
            prev_equity=float(row["prev_equity"]),
            last_decision_bar_ms=int(row["last_decision_bar_ms"]),
            in_progress_decision_bar_ms=(
                int(row["in_progress_decision_bar_ms"])
                if row["in_progress_decision_bar_ms"] is not None
                else None
            ),
            liquidated=bool(row["liquidated"]),
            liquidation_count=int(row["liquidation_count"]),
            liquidation_clearance=float(row["liquidation_clearance"]),
            cumulative_fees=float(row["cumulative_fees"]),
            cumulative_slippage_cost=float(row["cumulative_slippage_cost"]),
            cumulative_funding_pnl=float(row["cumulative_funding_pnl"]),
            cumulative_realized_pnl=float(row["cumulative_realized_pnl"]),
            last_vol_scale=float(row["last_vol_scale"]),
            last_dd_scale=float(row["last_dd_scale"]),
            kill_switch_active=bool(row["kill_switch_active"]),
            kill_switch_reason=(
                str(row["kill_switch_reason"]) if row["kill_switch_reason"] is not None else None
            ),
            kill_switch_triggered_at_ms=(
                int(row["kill_switch_triggered_at_ms"])
                if row["kill_switch_triggered_at_ms"] is not None
                else None
            ),
            kill_switch_details=raw_details if isinstance(raw_details, dict) else {},
            engine_state=raw_engine if isinstance(raw_engine, dict) else {},
            lagged_returns=tuple(float(v) for v in raw_returns),
            updated_at_ms=int(row["updated_at_ms"]),
        )

    def load_positions(self) -> dict[str, PositionSnapshot]:
        """Return all persisted open positions keyed by contract name."""
        rows = self._conn.execute("SELECT * FROM positions ORDER BY symbol ASC").fetchall()
        out: dict[str, PositionSnapshot] = {}
        for row in rows:
            sym = str(row["symbol"])
            out[sym] = PositionSnapshot(
                symbol=sym,
                quantity=float(row["quantity"]),
                entry_price=float(row["entry_price"]),
                mark_price=float(row["mark_price"]),
                notional=float(row["notional"]),
                unrealized_pnl=float(row["unrealized_pnl"]),
                maintenance_margin=float(row["maintenance_margin"]),
            )
        return out

    def load_fills(
        self,
        *,
        limit: int | None = None,
        newest_first: bool = False,
    ) -> tuple[FillRecord, ...]:
        """Load persisted fills ordered chronologically (or newest-first for status views)."""
        order = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM fills ORDER BY id {order}"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        rows = self._conn.execute(sql, params).fetchall()
        return tuple(
            FillRecord(
                decision_bar_ms=int(r["decision_bar_ms"]),
                symbol=str(r["symbol"]),
                side=cast(OrderSide, str(r["side"])),
                quantity=float(r["quantity"]),
                signed_quantity=float(r["signed_quantity"]),
                reference_price=float(r["reference_price"]),
                execution_price=float(r["execution_price"]),
                notional=float(r["notional"]),
                fee=float(r["fee"]),
                slippage_cost=float(r["slippage_cost"]),
                realized_pnl=float(r["realized_pnl"]),
                reduce_only=bool(r["reduce_only"]),
                reason=cast(FillReason, str(r["reason"])),
            )
            for r in rows
        )

    def load_funding_events(self, *, limit: int | None = None) -> tuple[FundingEvent, ...]:
        """Load persisted deduplicated Funding Settlement events in chronological order."""
        sql = "SELECT * FROM funding_events ORDER BY funding_time_ms ASC, id ASC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        rows = self._conn.execute(sql, params).fetchall()
        return tuple(
            FundingEvent(
                decision_bar_ms=int(r["decision_bar_ms"]),
                funding_time_ms=int(r["funding_time_ms"]),
                symbol=str(r["symbol"]),
                position_quantity=float(r["position_quantity"]),
                mark_price=float(r["mark_price"]),
                notional=float(r["notional"]),
                funding_rate=float(r["funding_rate"]),
                funding_interval_hours=int(r["funding_interval_hours"]),
                cash_flow=float(r["cash_flow"]),
            )
            for r in rows
        )

    def load_settled_funding_keys(self) -> set[tuple[str, int]]:
        """Return all `(symbol, funding_time_ms)` keys already settled in the ledger."""
        rows = self._conn.execute("SELECT symbol, funding_time_ms FROM funding_events").fetchall()
        return {(str(r["symbol"]), int(r["funding_time_ms"])) for r in rows}

    def load_fill_client_order_ids(self, *, decision_bar_ms: int | None = None) -> set[str]:
        """Return non-null `client_order_id` values already recorded in the fills table."""
        if decision_bar_ms is not None:
            rows = self._conn.execute(
                """
                SELECT client_order_id FROM fills
                WHERE decision_bar_ms = ? AND client_order_id IS NOT NULL
                """,
                (int(decision_bar_ms),),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT client_order_id FROM fills WHERE client_order_id IS NOT NULL"
            ).fetchall()
        return {str(r["client_order_id"]) for r in rows if r["client_order_id"]}

    def record_fill_if_new(
        self,
        fill: FillRecord,
        *,
        exchange_order_id: str | None = None,
        client_order_id: str | None = None,
        now_ms: int,
    ) -> bool:
        """Persist a single executed fill atomically, deduplicating by `client_order_id`."""
        if self._read_only:
            raise ExecutionError(f"Cannot record fill on read-only ledger {self._path}")
        with self._conn:
            if client_order_id:
                existing = self._conn.execute(
                    "SELECT 1 FROM fills WHERE client_order_id = ? LIMIT 1",
                    (client_order_id,),
                ).fetchone()
                if existing is not None:
                    return False
            self._conn.execute(
                """
                INSERT INTO fills (
                    decision_bar_ms, symbol, side, quantity, signed_quantity,
                    reference_price, execution_price, notional, fee, slippage_cost,
                    realized_pnl, reduce_only, reason, exchange_order_id, client_order_id,
                    recorded_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(fill.decision_bar_ms),
                    fill.symbol,
                    fill.side,
                    float(fill.quantity),
                    float(fill.signed_quantity),
                    float(fill.reference_price),
                    float(fill.execution_price),
                    float(fill.notional),
                    float(fill.fee),
                    float(fill.slippage_cost),
                    float(fill.realized_pnl),
                    1 if fill.reduce_only else 0,
                    fill.reason,
                    exchange_order_id,
                    client_order_id,
                    int(now_ms),
                ),
            )
        return True

    def load_in_progress_rebalance(self) -> RebalanceJournalEntry | None:
        """Return the active in-progress rebalance journal entry if a prior run crashed."""
        state = self.load_state()
        if state is None or state.in_progress_decision_bar_ms is None:
            return None
        row = self._conn.execute(
            """
            SELECT * FROM rebalance_journal
            WHERE decision_bar_ms = ? AND status = 'in_progress'
            """,
            (int(state.in_progress_decision_bar_ms),),
        ).fetchone()
        if row is None:
            return None
        raw_targets = json.loads(str(row["target_exposures_json"] or "{}"))
        targets = (
            {str(k).upper(): float(v) for k, v in raw_targets.items()}
            if isinstance(raw_targets, dict)
            else {}
        )
        return RebalanceJournalEntry(
            decision_bar_ms=int(row["decision_bar_ms"]),
            status=str(row["status"]),
            target_exposures=targets,
            started_at_ms=int(row["started_at_ms"]),
            completed_at_ms=(
                int(row["completed_at_ms"]) if row["completed_at_ms"] is not None else None
            ),
        )

    def load_latest_equity_snapshot(self) -> EquitySnapshotRecord | None:
        """Load the most recent persisted Decision Bar equity snapshot."""
        row = self._conn.execute(
            "SELECT * FROM equity_snapshots ORDER BY decision_bar_ms DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return EquitySnapshotRecord(
            decision_bar_ms=int(row["decision_bar_ms"]),
            wallet_balance=float(row["wallet_balance"]),
            unrealized_pnl=float(row["unrealized_pnl"]),
            equity=float(row["equity"]),
            maintenance_margin=float(row["maintenance_margin"]),
            margin_ratio=float(row["margin_ratio"]),
            gross_notional=float(row["gross_notional"]),
            net_notional=float(row["net_notional"]),
            gross_leverage=float(row["gross_leverage"]),
            net_exposure=float(row["net_exposure"]),
            peak_equity=float(row["peak_equity"]),
            drawdown=float(row["drawdown"]),
            vol_scale=float(row["vol_scale"]),
            drawdown_scale=float(row["drawdown_scale"]),
            kill_switch_triggered=bool(row["kill_switch_triggered"]),
            liquidated=bool(row["liquidated"]),
            liquidation_count=int(row["liquidation_count"]),
            cumulative_fees=float(row["cumulative_fees"]),
            cumulative_slippage_cost=float(row["cumulative_slippage_cost"]),
            cumulative_funding_pnl=float(row["cumulative_funding_pnl"]),
            cumulative_realized_pnl=float(row["cumulative_realized_pnl"]),
            rebalanced=bool(row["rebalanced"]),
            fill_count=int(row["fill_count"]),
            bar_fees=float(row["bar_fees"]),
            bar_slippage_cost=float(row["bar_slippage_cost"]),
            bar_funding_pnl=float(row["bar_funding_pnl"]),
            bar_turnover=float(row["bar_turnover"]),
            recorded_at_ms=int(row["recorded_at_ms"]),
        )

    def load_latest_attribution(self) -> tuple[AttributionRecord, ...]:
        """Load all per-Factor attribution rows for the latest recorded Decision Bar."""
        latest = self._conn.execute(
            "SELECT MAX(decision_bar_ms) AS max_bar FROM attribution_snapshots"
        ).fetchone()
        if latest is None or latest["max_bar"] is None:
            return ()
        bar_ms = int(latest["max_bar"])
        rows = self._conn.execute(
            """
            SELECT * FROM attribution_snapshots
            WHERE decision_bar_ms = ?
            ORDER BY factor_name ASC, symbol ASC
            """,
            (bar_ms,),
        ).fetchall()
        return tuple(
            AttributionRecord(
                decision_bar_ms=int(r["decision_bar_ms"]),
                symbol=str(r["symbol"]),
                factor_name=str(r["factor_name"]),
                score_contribution=float(r["score_contribution"]),
                exposure_contribution=float(r["exposure_contribution"]),
                composite_score=(
                    float(r["composite_score"]) if r["composite_score"] is not None else None
                ),
                target_exposure=float(r["target_exposure"]),
                macro_offset_exposure=float(r["macro_offset_exposure"]),
            )
            for r in rows
        )

    def begin_rebalance(
        self,
        *,
        decision_bar_ms: int,
        target_exposures: Mapping[str, float],
        now_ms: int,
    ) -> None:
        """Record an in-progress Decision Bar rebalance prior to submitting orders (crash hook)."""
        with self._conn:
            self._conn.execute(
                """
                UPDATE runtime_state
                SET in_progress_decision_bar_ms = ?, updated_at_ms = ?
                WHERE id = 1
                """,
                (int(decision_bar_ms), int(now_ms)),
            )
            self._conn.execute(
                """
                INSERT INTO rebalance_journal (
                    decision_bar_ms, status, target_exposures_json, started_at_ms, completed_at_ms
                ) VALUES (?, 'in_progress', ?, ?, NULL)
                ON CONFLICT(decision_bar_ms) DO UPDATE SET
                    status = 'in_progress',
                    target_exposures_json = excluded.target_exposures_json,
                    started_at_ms = excluded.started_at_ms,
                    completed_at_ms = NULL
                """,
                (
                    int(decision_bar_ms),
                    json.dumps({k: float(v) for k, v in sorted(target_exposures.items())}),
                    int(now_ms),
                ),
            )

    def record_funding_events(
        self,
        events: Sequence[FundingEvent],
        *,
        now_ms: int,
    ) -> int:
        """Persist Funding Settlement events idempotently (deduplicated by contract & time)."""
        if not events:
            return 0
        inserted = 0
        with self._conn:
            for ev in events:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO funding_events (
                        decision_bar_ms, funding_time_ms, symbol, position_quantity,
                        mark_price, notional, funding_rate, funding_interval_hours,
                        cash_flow, recorded_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(ev.decision_bar_ms),
                        int(ev.funding_time_ms),
                        ev.symbol,
                        float(ev.position_quantity),
                        float(ev.mark_price),
                        float(ev.notional),
                        float(ev.funding_rate),
                        int(ev.funding_interval_hours),
                        float(ev.cash_flow),
                        int(now_ms),
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def set_kill_switch(
        self,
        *,
        active: bool,
        reason: str | None = None,
        triggered_at_ms: int | None = None,
        details: Mapping[str, Any] | None = None,
        now_ms: int,
    ) -> None:
        """Latch or clear the persistent Kill-Switch state in SQLite."""
        with self._conn:
            self._conn.execute(
                """
                UPDATE runtime_state
                SET kill_switch_active = ?,
                    kill_switch_reason = ?,
                    kill_switch_triggered_at_ms = ?,
                    kill_switch_details_json = ?,
                    updated_at_ms = ?
                WHERE id = 1
                """,
                (
                    1 if active else 0,
                    reason if active else None,
                    int(triggered_at_ms) if (active and triggered_at_ms is not None) else None,
                    json.dumps(dict(details) if (active and details is not None) else {}),
                    int(now_ms),
                ),
            )

    def acknowledge_kill_switch(
        self,
        *,
        operator_note: str,
        now_ms: int,
        rebaseline_peak_equity: bool = False,
    ) -> RuntimeLedgerState:
        """Explicitly clear a latched Kill-Switch after operator review and persist audit trail."""
        cleaned_note = operator_note.strip()
        if not cleaned_note:
            raise ValueError("operator_note must be non-empty when acknowledging a Kill-Switch")
        if self._read_only:
            raise ExecutionError(f"Cannot acknowledge Kill-Switch on read-only ledger {self._path}")

        state = self.load_state()
        if state is None:
            raise ExecutionError(f"SQLite audit ledger at {self._path} is empty/uninitialized")

        updated_engine_state = dict(state.engine_state)
        if updated_engine_state:
            updated_engine_state["kill_switch_triggered"] = False

        ack_details: dict[str, Any] = {
            "acknowledged": True,
            "acknowledged_at_ms": int(now_ms),
            "operator_note": cleaned_note,
            "previous_reason": state.kill_switch_reason,
            "previous_triggered_at_ms": state.kill_switch_triggered_at_ms,
            "rebaselined_peak_equity": bool(rebaseline_peak_equity),
        }

        next_peak = state.peak_equity
        if rebaseline_peak_equity:
            positions = self.load_positions()
            current_equity = state.wallet_balance + sum(
                pos.unrealized_pnl for pos in positions.values()
            )
            if math.isfinite(current_equity) and current_equity > 0.0:
                next_peak = current_equity

        with self._conn:
            self._conn.execute(
                """
                UPDATE runtime_state
                SET kill_switch_active = 0,
                    kill_switch_reason = NULL,
                    kill_switch_triggered_at_ms = NULL,
                    kill_switch_details_json = ?,
                    carried_attribution_json = ?,
                    peak_equity = ?,
                    last_dd_scale = 1.0,
                    updated_at_ms = ?
                WHERE id = 1
                """,
                (
                    json.dumps(ack_details),
                    json.dumps(updated_engine_state),
                    float(next_peak),
                    int(now_ms),
                ),
            )
        refreshed = self.load_state()
        if refreshed is None:
            raise ExecutionError(f"Failed to reload ledger state at {self._path}")
        return refreshed

    def record_kill_switch_flatten(
        self,
        *,
        account: AccountSnapshot,
        positions: Mapping[str, PositionSnapshot],
        fills: Sequence[FillRecord],
        now_ms: int,
        fill_order_ids: Sequence[tuple[str | None, str | None]] | None = None,
    ) -> None:
        """Atomically persist positions, wallet balance, and flatten fills after Kill-Switch."""
        if self._read_only:
            raise ExecutionError(
                f"Cannot record Kill-Switch flatten on read-only ledger {self._path}"
            )
        with self._conn:
            self._conn.execute(
                """
                UPDATE runtime_state
                SET wallet_balance = ?,
                    peak_equity = MAX(peak_equity, ?),
                    prev_equity = ?,
                    cumulative_fees = ?,
                    cumulative_slippage_cost = ?,
                    cumulative_funding_pnl = ?,
                    cumulative_realized_pnl = ?,
                    updated_at_ms = ?
                WHERE id = 1
                """,
                (
                    float(account.wallet_balance),
                    float(account.peak_equity),
                    float(account.equity),
                    float(account.cumulative_fees),
                    float(account.cumulative_slippage_cost),
                    float(account.cumulative_funding_pnl),
                    float(account.cumulative_realized_pnl),
                    int(now_ms),
                ),
            )
            self._conn.execute("DELETE FROM positions")
            for sym in sorted(positions):
                pos = positions[sym]
                if abs(pos.quantity) <= 1e-12:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO positions (
                        symbol, quantity, entry_price, mark_price,
                        notional, unrealized_pnl, maintenance_margin, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pos.symbol,
                        float(pos.quantity),
                        float(pos.entry_price),
                        float(pos.mark_price),
                        float(pos.notional),
                        float(pos.unrealized_pnl),
                        float(pos.maintenance_margin),
                        int(now_ms),
                    ),
                )
            for idx, fill in enumerate(fills):
                ex_id: str | None = None
                cl_id: str | None = None
                if fill_order_ids is not None and idx < len(fill_order_ids):
                    ex_id, cl_id = fill_order_ids[idx]
                if cl_id:
                    existing_fill = self._conn.execute(
                        "SELECT 1 FROM fills WHERE client_order_id = ? LIMIT 1",
                        (cl_id,),
                    ).fetchone()
                    if existing_fill is not None:
                        continue
                self._conn.execute(
                    """
                    INSERT INTO fills (
                        decision_bar_ms, symbol, side, quantity, signed_quantity,
                        reference_price, execution_price, notional, fee, slippage_cost,
                        realized_pnl, reduce_only, reason, exchange_order_id, client_order_id,
                        recorded_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(fill.decision_bar_ms),
                        fill.symbol,
                        fill.side,
                        float(fill.quantity),
                        float(fill.signed_quantity),
                        float(fill.reference_price),
                        float(fill.execution_price),
                        float(fill.notional),
                        float(fill.fee),
                        float(fill.slippage_cost),
                        float(fill.realized_pnl),
                        1 if fill.reduce_only else 0,
                        fill.reason,
                        ex_id,
                        cl_id,
                        int(now_ms),
                    ),
                )

    def commit_decision_bar(
        self,
        *,
        decision_bar_ms: int,
        account: AccountSnapshot,
        positions: Mapping[str, PositionSnapshot],
        fills: Sequence[FillRecord],
        funding_events: Sequence[FundingEvent],
        attribution: BarAttribution | None,
        rebalanced: bool,
        bar_fees: float,
        bar_slippage_cost: float,
        bar_funding_pnl: float,
        bar_turnover: float,
        vol_scale: float,
        drawdown_scale: float,
        liquidation_clearance: float,
        prev_equity: float,
        lagged_returns: Sequence[float],
        engine_state: Mapping[str, Any],
        now_ms: int,
        fill_order_ids: Sequence[tuple[str | None, str | None]] | None = None,
        kill_switch_triggered: bool | None = None,
        kill_switch_reason: str | None = None,
    ) -> None:
        """Atomically persist all state transitions for one closed Decision Bar."""
        bar_ms = int(decision_bar_ms)
        ks_from_engine = bool(engine_state.get("kill_switch_triggered", False))
        effective_ks = (
            bool(kill_switch_triggered) if kill_switch_triggered is not None else ks_from_engine
        )
        safe_margin_ratio = account.margin_ratio if math.isfinite(account.margin_ratio) else 1e9

        with self._conn:
            existing_ks_row = self._conn.execute(
                """
                SELECT kill_switch_active, kill_switch_reason, kill_switch_triggered_at_ms
                FROM runtime_state WHERE id = 1
                """
            ).fetchone()
            prev_ks_active = (
                bool(existing_ks_row["kill_switch_active"]) if existing_ks_row else False
            )
            prev_ks_reason = (
                str(existing_ks_row["kill_switch_reason"])
                if (existing_ks_row and existing_ks_row["kill_switch_reason"] is not None)
                else None
            )
            prev_ks_at = (
                int(existing_ks_row["kill_switch_triggered_at_ms"])
                if (existing_ks_row and existing_ks_row["kill_switch_triggered_at_ms"] is not None)
                else None
            )

            next_ks_active = prev_ks_active or effective_ks
            next_ks_reason: str | None
            next_ks_at: int | None
            if next_ks_active and not prev_ks_active:
                next_ks_reason = kill_switch_reason or "drawdown_kill_threshold"
                next_ks_at = int(now_ms)
            else:
                next_ks_reason = prev_ks_reason
                next_ks_at = prev_ks_at

            self._conn.execute(
                """
                UPDATE runtime_state
                SET wallet_balance = ?,
                    peak_equity = MAX(peak_equity, ?),
                    prev_equity = ?,
                    last_decision_bar_ms = ?,
                    in_progress_decision_bar_ms = NULL,
                    liquidated = ?,
                    liquidation_count = ?,
                    liquidation_clearance = ?,
                    cumulative_fees = ?,
                    cumulative_slippage_cost = ?,
                    cumulative_funding_pnl = ?,
                    cumulative_realized_pnl = ?,
                    last_vol_scale = ?,
                    last_dd_scale = ?,
                    kill_switch_active = ?,
                    kill_switch_reason = ?,
                    kill_switch_triggered_at_ms = ?,
                    carried_attribution_json = ?,
                    lagged_returns_json = ?,
                    updated_at_ms = ?
                WHERE id = 1
                """,
                (
                    float(account.wallet_balance),
                    float(account.peak_equity),
                    float(prev_equity),
                    bar_ms,
                    1 if account.liquidated else 0,
                    int(account.liquidation_count),
                    float(liquidation_clearance),
                    float(account.cumulative_fees),
                    float(account.cumulative_slippage_cost),
                    float(account.cumulative_funding_pnl),
                    float(account.cumulative_realized_pnl),
                    float(vol_scale),
                    float(drawdown_scale),
                    1 if next_ks_active else 0,
                    next_ks_reason,
                    next_ks_at,
                    json.dumps(dict(engine_state)),
                    json.dumps([float(r) for r in lagged_returns]),
                    int(now_ms),
                ),
            )

            self._conn.execute("DELETE FROM positions")
            for sym in sorted(positions):
                pos = positions[sym]
                if abs(pos.quantity) <= 1e-12:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO positions (
                        symbol, quantity, entry_price, mark_price,
                        notional, unrealized_pnl, maintenance_margin, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pos.symbol,
                        float(pos.quantity),
                        float(pos.entry_price),
                        float(pos.mark_price),
                        float(pos.notional),
                        float(pos.unrealized_pnl),
                        float(pos.maintenance_margin),
                        int(now_ms),
                    ),
                )

            for idx, fill in enumerate(fills):
                ex_id: str | None = None
                cl_id: str | None = None
                if fill_order_ids is not None and idx < len(fill_order_ids):
                    ex_id, cl_id = fill_order_ids[idx]
                if cl_id:
                    existing_fill = self._conn.execute(
                        "SELECT 1 FROM fills WHERE client_order_id = ? LIMIT 1",
                        (cl_id,),
                    ).fetchone()
                    if existing_fill is not None:
                        continue
                self._conn.execute(
                    """
                    INSERT INTO fills (
                        decision_bar_ms, symbol, side, quantity, signed_quantity,
                        reference_price, execution_price, notional, fee, slippage_cost,
                        realized_pnl, reduce_only, reason, exchange_order_id, client_order_id,
                        recorded_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(fill.decision_bar_ms),
                        fill.symbol,
                        fill.side,
                        float(fill.quantity),
                        float(fill.signed_quantity),
                        float(fill.reference_price),
                        float(fill.execution_price),
                        float(fill.notional),
                        float(fill.fee),
                        float(fill.slippage_cost),
                        float(fill.realized_pnl),
                        1 if fill.reduce_only else 0,
                        fill.reason,
                        ex_id,
                        cl_id,
                        int(now_ms),
                    ),
                )

            for ev in funding_events:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO funding_events (
                        decision_bar_ms, funding_time_ms, symbol, position_quantity,
                        mark_price, notional, funding_rate, funding_interval_hours,
                        cash_flow, recorded_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(ev.decision_bar_ms),
                        int(ev.funding_time_ms),
                        ev.symbol,
                        float(ev.position_quantity),
                        float(ev.mark_price),
                        float(ev.notional),
                        float(ev.funding_rate),
                        int(ev.funding_interval_hours),
                        float(ev.cash_flow),
                        int(now_ms),
                    ),
                )

            self._conn.execute(
                """
                INSERT OR REPLACE INTO equity_snapshots (
                    decision_bar_ms, wallet_balance, unrealized_pnl, equity,
                    maintenance_margin, margin_ratio, gross_notional, net_notional,
                    gross_leverage, net_exposure, peak_equity, drawdown,
                    vol_scale, drawdown_scale, kill_switch_triggered,
                    liquidated, liquidation_count,
                    cumulative_fees, cumulative_slippage_cost,
                    cumulative_funding_pnl, cumulative_realized_pnl,
                    rebalanced, fill_count, bar_fees, bar_slippage_cost,
                    bar_funding_pnl, bar_turnover, recorded_at_ms
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    bar_ms,
                    float(account.wallet_balance),
                    float(account.unrealized_pnl),
                    float(account.equity),
                    float(account.maintenance_margin),
                    float(safe_margin_ratio),
                    float(account.gross_notional),
                    float(account.net_notional),
                    float(account.gross_leverage),
                    float(account.net_exposure),
                    float(account.peak_equity),
                    float(account.drawdown),
                    float(vol_scale),
                    float(drawdown_scale),
                    1 if next_ks_active else 0,
                    1 if account.liquidated else 0,
                    int(account.liquidation_count),
                    float(account.cumulative_fees),
                    float(account.cumulative_slippage_cost),
                    float(account.cumulative_funding_pnl),
                    float(account.cumulative_realized_pnl),
                    1 if rebalanced else 0,
                    len(fills),
                    float(bar_fees),
                    float(bar_slippage_cost),
                    float(bar_funding_pnl),
                    float(bar_turnover),
                    int(now_ms),
                ),
            )

            if attribution is not None:
                self._conn.execute(
                    "DELETE FROM attribution_snapshots WHERE decision_bar_ms = ?",
                    (bar_ms,),
                )
                for fname in attribution.factor_names:
                    s_map = attribution.factor_score_contributions[fname]
                    e_map = attribution.factor_exposure_contributions[fname]
                    for sym in attribution.symbols:
                        comp = attribution.composite_scores[sym]
                        self._conn.execute(
                            """
                            INSERT INTO attribution_snapshots (
                                decision_bar_ms, symbol, factor_name,
                                score_contribution, exposure_contribution,
                                composite_score, target_exposure, macro_offset_exposure
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                bar_ms,
                                sym,
                                fname,
                                float(s_map[sym]),
                                float(e_map[sym]),
                                float(comp) if math.isfinite(comp) else None,
                                float(attribution.target_exposures[sym]),
                                float(attribution.macro_offset_exposures[sym]),
                            ),
                        )

            self._conn.execute(
                """
                UPDATE rebalance_journal
                SET status = 'completed', completed_at_ms = ?
                WHERE decision_bar_ms = ?
                """,
                (int(now_ms), bar_ms),
            )

    def build_status_snapshot(self, *, recent_fills_limit: int = 10) -> RuntimeStatusSnapshot:
        """Assemble a complete operational status snapshot from persisted SQLite tables."""
        state = self.load_state()
        if state is None:
            raise ExecutionError(f"SQLite audit ledger at {self._path} is empty/uninitialized")

        portfolio_cfg = state.load_portfolio_config()
        risk = portfolio_cfg.risk_envelope
        latest_eq = self.load_latest_equity_snapshot()
        raw_positions = self.load_positions()

        if latest_eq is not None:
            equity = latest_eq.equity
            unrealized_pnl = latest_eq.unrealized_pnl
            maintenance_margin = latest_eq.maintenance_margin
            margin_ratio = latest_eq.margin_ratio
            gross_notional = latest_eq.gross_notional
            net_notional = latest_eq.net_notional
            gross_leverage = latest_eq.gross_leverage
            net_exposure = latest_eq.net_exposure
            peak_equity = max(state.peak_equity, latest_eq.peak_equity)
            drawdown = max(0.0, 1.0 - equity / peak_equity) if peak_equity > 0.0 else 0.0
        else:
            unrealized_pnl = sum(p.unrealized_pnl for p in raw_positions.values())
            equity = state.wallet_balance + unrealized_pnl
            maintenance_margin = sum(p.maintenance_margin for p in raw_positions.values())
            gross_notional = sum(abs(p.notional) for p in raw_positions.values())
            net_notional = sum(p.notional for p in raw_positions.values())
            gross_leverage = (gross_notional / equity) if equity > 0.0 else 0.0
            net_exposure = (net_notional / equity) if equity > 0.0 else 0.0
            margin_ratio = (maintenance_margin / equity) if equity > 0.0 else 0.0
            peak_equity = max(state.peak_equity, equity)
            drawdown = max(0.0, 1.0 - equity / peak_equity) if peak_equity > 0.0 else 0.0

        total_return = (equity / state.initial_equity) - 1.0 if state.initial_equity > 0.0 else 0.0
        pos_summaries = tuple(
            StatusPositionSummary(
                symbol=p.symbol,
                quantity=p.quantity,
                entry_price=p.entry_price,
                mark_price=p.mark_price,
                notional=p.notional,
                exposure_fraction=(p.notional / equity) if equity > 0.0 else 0.0,
                unrealized_pnl=p.unrealized_pnl,
                maintenance_margin=p.maintenance_margin,
            )
            for p in raw_positions.values()
        )

        attr_rows = self.load_latest_attribution()
        by_factor: dict[str, dict[str, float]] = {}
        for rec in attr_rows:
            by_factor.setdefault(rec.factor_name, {})[rec.symbol] = rec.exposure_contribution
        factor_summaries: dict[str, FactorAttributionSummary] = {}
        for fname in sorted(by_factor):
            cmap = by_factor[fname]
            factor_summaries[fname] = FactorAttributionSummary(
                factor_name=fname,
                net_exposure_contribution=float(sum(cmap.values())),
                gross_exposure_contribution=float(sum(abs(v) for v in cmap.values())),
                contract_contributions=dict(sorted(cmap.items())),
            )

        recent_fills = self.load_fills(limit=max(0, int(recent_fills_limit)), newest_first=True)
        fill_count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM fills").fetchone()
        funding_count_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM funding_events"
        ).fetchone()
        bar_count_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM equity_snapshots"
        ).fetchone()

        return RuntimeStatusSnapshot(
            ledger_path=str(self._path),
            mode=state.mode,
            portfolio_name=state.portfolio_name,
            last_decision_bar_ms=state.last_decision_bar_ms,
            last_decision_bar_utc=_format_utc_ms(state.last_decision_bar_ms),
            in_progress_decision_bar_ms=state.in_progress_decision_bar_ms,
            initial_equity=state.initial_equity,
            wallet_balance=state.wallet_balance,
            unrealized_pnl=unrealized_pnl,
            equity=equity,
            total_return=total_return,
            peak_equity=peak_equity,
            drawdown=drawdown,
            drawdown_half_threshold=risk.drawdown_half_threshold,
            drawdown_kill_threshold=risk.drawdown_kill_threshold,
            drawdown_headroom_to_half=max(0.0, risk.drawdown_half_threshold - drawdown),
            drawdown_headroom_to_kill=max(0.0, risk.drawdown_kill_threshold - drawdown),
            gross_notional=gross_notional,
            net_notional=net_notional,
            gross_leverage=gross_leverage,
            net_exposure=net_exposure,
            maintenance_margin=maintenance_margin,
            margin_ratio=margin_ratio,
            cumulative_funding_pnl=state.cumulative_funding_pnl,
            cumulative_fees=state.cumulative_fees,
            cumulative_slippage_cost=state.cumulative_slippage_cost,
            cumulative_realized_pnl=state.cumulative_realized_pnl,
            liquidated=state.liquidated,
            liquidation_count=state.liquidation_count,
            kill_switch_active=state.kill_switch_active,
            kill_switch_reason=state.kill_switch_reason,
            kill_switch_triggered_at_ms=state.kill_switch_triggered_at_ms,
            positions=pos_summaries,
            factor_attribution=factor_summaries,
            recent_fills=recent_fills,
            total_fill_count=int(fill_count_row["cnt"]) if fill_count_row else 0,
            total_funding_event_count=int(funding_count_row["cnt"]) if funding_count_row else 0,
            total_decision_bars=int(bar_count_row["cnt"]) if bar_count_row else 0,
            updated_at_ms=state.updated_at_ms,
        )
