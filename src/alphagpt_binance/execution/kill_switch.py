"""Automated Kill-Switch safety guard with SQLite persistence and explicit operator reset."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    Broker,
    ExecutionError,
    FillRecord,
    ReconciliationReport,
)
from alphagpt_binance.execution.ledger import RuntimeLedgerState, RuntimeMode, SQLiteAuditLedger
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookNotifier,
    redact_sensitive_data,
)
from alphagpt_binance.runtime.clock import Clock

KillSwitchReason = Literal[
    "hard_drawdown",
    "stale_market_data",
    "consecutive_order_failures",
    "reconciliation_mismatch",
    "manual",
]


class KillSwitchActiveError(ExecutionError):
    """Raised when startup or trading is attempted while a latched Kill-Switch is active."""

    def __init__(
        self,
        *,
        reason: str | None,
        triggered_at_ms: int | None,
        ledger_path: str,
    ) -> None:
        self.reason = reason
        self.triggered_at_ms = triggered_at_ms
        self.ledger_path = ledger_path
        super().__init__(
            f"Kill-Switch is ACTIVE in ledger {ledger_path} "
            f"(reason={reason or 'unknown'}, triggered_at_ms={triggered_at_ms}); "
            "refusing to resume trading until an operator explicitly acknowledges and clears it "
            "via `--ack-kill-switch <note>` or `acknowledge_kill_switch(...)`."
        )


@dataclass(frozen=True, slots=True)
class KillSwitchConfig:
    """Configuration for the automated Kill-Switch safety guard across all execution modes."""

    drawdown_kill_threshold: float | None = None
    stale_feed_threshold_ms: int = 60_000
    max_consecutive_order_failures: int = 3
    max_consecutive_reconciliation_mismatches: int = 1
    flatten_on_kill_switch: bool = True

    def __post_init__(self) -> None:
        if self.drawdown_kill_threshold is not None and (
            not math.isfinite(self.drawdown_kill_threshold)
            or not (0.0 < self.drawdown_kill_threshold < 1.0)
        ):
            raise ValueError(
                "KillSwitchConfig.drawdown_kill_threshold must be in (0, 1) or None, "
                f"got {self.drawdown_kill_threshold!r}"
            )
        if self.stale_feed_threshold_ms <= 0:
            raise ValueError(
                "KillSwitchConfig.stale_feed_threshold_ms must be > 0, "
                f"got {self.stale_feed_threshold_ms!r}"
            )
        if self.max_consecutive_order_failures < 1:
            raise ValueError(
                "KillSwitchConfig.max_consecutive_order_failures must be >= 1, "
                f"got {self.max_consecutive_order_failures!r}"
            )
        if self.max_consecutive_reconciliation_mismatches < 1:
            raise ValueError(
                "KillSwitchConfig.max_consecutive_reconciliation_mismatches must be >= 1, "
                f"got {self.max_consecutive_reconciliation_mismatches!r}"
            )


@dataclass(frozen=True, slots=True)
class KillSwitchTriggerEvent:
    """Structured record returned when the Kill-Switch activates and latches."""

    reason: KillSwitchReason
    triggered_at_ms: int
    details: Mapping[str, Any] = field(default_factory=dict)
    flattened: bool = False
    flatten_fill_count: int = 0
    flatten_fills: tuple[FillRecord, ...] = ()
    flatten_error: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


class KillSwitchGuard:
    """Continuous safety circuit breaker shared by Dry-Run Mode, Canary Mode, and Live Mode.

    Monitors:
    1. Hard drawdown breach (`account.drawdown >= drawdown_kill_threshold`)
    2. Stale market data (`clock.now_ms() - event_received_at_ms > stale_feed_threshold_ms`)
    3. Consecutive order execution failures (`>= max_consecutive_order_failures`)
    4. Exchange/ledger reconciliation mismatch (`not report.in_sync`)

    On trigger, immediately latches `kill_switch_active=True` in SQLite, stops all new opening
    orders, optionally executes `force_flatten` on open positions, emits a structured JSON log,
    and dispatches an urgent Webhook alert.
    """

    def __init__(
        self,
        *,
        ledger: SQLiteAuditLedger,
        clock: Clock,
        mode: RuntimeMode,
        portfolio_name: str,
        config: KillSwitchConfig | None = None,
        default_drawdown_kill_threshold: float = 0.25,
        logger: StructuredJsonLogger | None = None,
        notifier: WebhookNotifier | None = None,
    ) -> None:
        self._ledger = ledger
        self._clock = clock
        self._mode = mode
        self._portfolio_name = portfolio_name
        self._config = config if config is not None else KillSwitchConfig()
        self._drawdown_threshold: float = (
            self._config.drawdown_kill_threshold
            if self._config.drawdown_kill_threshold is not None
            else float(default_drawdown_kill_threshold)
        )
        self._logger = logger
        self._notifier = notifier

        self._consecutive_order_failures: int = 0
        self._consecutive_reconciliation_mismatches: int = 0
        self._active: bool = False
        self._reason: str | None = None
        self._triggered_at_ms: int | None = None
        self._last_trigger_event: KillSwitchTriggerEvent | None = None

        self._hydrate_from_ledger()

    def _hydrate_from_ledger(self) -> None:
        state = self._ledger.load_state()
        if state is not None and state.kill_switch_active:
            self._active = True
            self._reason = state.kill_switch_reason
            self._triggered_at_ms = state.kill_switch_triggered_at_ms

    @property
    def config(self) -> KillSwitchConfig:
        return self._config

    @property
    def drawdown_kill_threshold(self) -> float:
        return self._drawdown_threshold

    @property
    def active(self) -> bool:
        return self._active

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def triggered_at_ms(self) -> int | None:
        return self._triggered_at_ms

    @property
    def consecutive_order_failures(self) -> int:
        return self._consecutive_order_failures

    @property
    def consecutive_reconciliation_mismatches(self) -> int:
        return self._consecutive_reconciliation_mismatches

    @property
    def last_trigger_event(self) -> KillSwitchTriggerEvent | None:
        return self._last_trigger_event

    def enforce_startup_latch(self) -> None:
        """Refuse to resume trading if the SQLite ledger already holds an active Kill-Switch."""
        self._hydrate_from_ledger()
        if not self._active:
            return
        if self._logger is not None:
            self._logger.error(
                "kill_switch_blocked_startup",
                portfolio_name=self._portfolio_name,
                reason=self._reason,
                triggered_at_ms=self._triggered_at_ms,
                ledger_path=str(self._ledger.path),
            )
        raise KillSwitchActiveError(
            reason=self._reason,
            triggered_at_ms=self._triggered_at_ms,
            ledger_path=str(self._ledger.path),
        )

    def check_drawdown(
        self,
        account: AccountSnapshot,
        *,
        decision_bar_ms: int,
        broker: Broker | None = None,
    ) -> KillSwitchTriggerEvent | None:
        """Evaluate the hard drawdown Kill-Switch threshold against current account drawdown."""
        if self._active:
            return self._last_trigger_event
        if account.drawdown >= self._drawdown_threshold - 1e-12:
            return self.trigger(
                reason="hard_drawdown",
                decision_bar_ms=decision_bar_ms,
                details={
                    "drawdown": account.drawdown,
                    "threshold": self._drawdown_threshold,
                    "equity": account.equity,
                    "peak_equity": account.peak_equity,
                },
                broker=broker,
            )
        return None

    def check_market_freshness(
        self,
        *,
        event_received_at_ms: int,
        decision_bar_ms: int,
        broker: Broker | None = None,
    ) -> KillSwitchTriggerEvent | None:
        """Evaluate market feed staleness against `stale_feed_threshold_ms`."""
        if self._active:
            return self._last_trigger_event
        if event_received_at_ms <= 0:
            return None
        now_ms = self._clock.now_ms()
        lag_ms = now_ms - int(event_received_at_ms)
        if lag_ms > self._config.stale_feed_threshold_ms:
            return self.trigger(
                reason="stale_market_data",
                decision_bar_ms=decision_bar_ms,
                details={
                    "lag_ms": lag_ms,
                    "threshold_ms": self._config.stale_feed_threshold_ms,
                    "event_received_at_ms": int(event_received_at_ms),
                    "clock_now_ms": now_ms,
                },
                broker=broker,
            )
        return None

    def record_order_success(self) -> None:
        """Reset consecutive order failure counter after a successful Broker execution."""
        self._consecutive_order_failures = 0

    def record_order_failure(
        self,
        *,
        error: str,
        decision_bar_ms: int,
        broker: Broker | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> KillSwitchTriggerEvent | None:
        """Record an order execution failure and trigger Kill-Switch when threshold is reached."""
        if self._active:
            return self._last_trigger_event
        self._consecutive_order_failures += 1
        if self._logger is not None:
            self._logger.warning(
                "order_execution_failed",
                portfolio_name=self._portfolio_name,
                decision_bar_ms=decision_bar_ms,
                consecutive_failures=self._consecutive_order_failures,
                threshold=self._config.max_consecutive_order_failures,
                error=error,
            )
        if self._consecutive_order_failures >= self._config.max_consecutive_order_failures:
            merged_details: dict[str, Any] = {
                "consecutive_order_failures": self._consecutive_order_failures,
                "threshold": self._config.max_consecutive_order_failures,
                "last_error": error,
            }
            if details:
                merged_details.update(dict(details))
            return self.trigger(
                reason="consecutive_order_failures",
                decision_bar_ms=decision_bar_ms,
                details=merged_details,
                broker=broker,
            )
        return None

    def check_reconciliation(
        self,
        report: ReconciliationReport,
        *,
        broker: Broker | None = None,
    ) -> KillSwitchTriggerEvent | None:
        """Evaluate Broker/ledger reconciliation health and trigger Kill-Switch on mismatch."""
        if self._active:
            return self._last_trigger_event
        if report.in_sync:
            self._consecutive_reconciliation_mismatches = 0
            return None

        self._consecutive_reconciliation_mismatches += 1
        if (
            self._consecutive_reconciliation_mismatches
            >= self._config.max_consecutive_reconciliation_mismatches
        ):
            return self.trigger(
                reason="reconciliation_mismatch",
                decision_bar_ms=report.decision_bar_ms,
                details={
                    "consecutive_mismatches": self._consecutive_reconciliation_mismatches,
                    "equity_discrepancy": report.equity_discrepancy,
                    "position_discrepancies": dict(report.position_discrepancies),
                    "notes": list(report.notes),
                },
                broker=broker,
            )
        return None

    def trigger(
        self,
        *,
        reason: KillSwitchReason,
        decision_bar_ms: int,
        details: Mapping[str, Any] | None = None,
        broker: Broker | None = None,
    ) -> KillSwitchTriggerEvent:
        """Latch Kill-Switch in SQLite immediately, optionally flatten positions, log, and alert."""
        if self._active and self._last_trigger_event is not None:
            return self._last_trigger_event

        now_ms = self._clock.now_ms()
        safe_details: dict[str, Any] = redact_sensitive_data(dict(details or {}))
        safe_details["decision_bar_ms"] = int(decision_bar_ms)
        safe_details["flatten_on_kill_switch"] = self._config.flatten_on_kill_switch

        # Persist latch FIRST so even a crash during flattening cannot bypass protection.
        self._active = True
        self._reason = reason
        self._triggered_at_ms = now_ms
        self._ledger.set_kill_switch(
            active=True,
            reason=reason,
            triggered_at_ms=now_ms,
            details=safe_details,
            now_ms=now_ms,
        )

        flattened = False
        flatten_fills: tuple[FillRecord, ...] = ()
        flatten_error: str | None = None

        if self._config.flatten_on_kill_switch and broker is not None:
            try:
                open_positions = broker.get_positions()
                open_symbols = tuple(
                    sorted(sym for sym, pos in open_positions.items() if abs(pos.quantity) > 1e-12)
                )
                if open_symbols:
                    targets = {sym: 0.0 for sym in open_symbols}
                    rebal_res = broker.execute_target_exposures(
                        decision_bar_ms,
                        targets,
                        force_flatten_symbols=open_symbols,
                        reason="kill_switch",
                    )
                    flatten_fills = rebal_res.fills
                    flattened = True
                    self._ledger.record_kill_switch_flatten(
                        account=rebal_res.account_after,
                        positions=broker.get_positions(),
                        fills=flatten_fills,
                        now_ms=self._clock.now_ms(),
                        fill_order_ids=rebal_res.fill_order_ids or None,
                    )
            except Exception as exc:
                flatten_error = str(exc)
                safe_details["flatten_error"] = flatten_error

        safe_details["flattened"] = flattened
        safe_details["flatten_fill_count"] = len(flatten_fills)
        self._ledger.set_kill_switch(
            active=True,
            reason=reason,
            triggered_at_ms=now_ms,
            details=safe_details,
            now_ms=self._clock.now_ms(),
        )

        event = KillSwitchTriggerEvent(
            reason=reason,
            triggered_at_ms=now_ms,
            details=safe_details,
            flattened=flattened,
            flatten_fill_count=len(flatten_fills),
            flatten_fills=flatten_fills,
            flatten_error=flatten_error,
        )
        self._last_trigger_event = event

        if self._logger is not None:
            self._logger.critical(
                "kill_switch_triggered",
                portfolio_name=self._portfolio_name,
                reason=reason,
                triggered_at_ms=now_ms,
                flattened=flattened,
                flatten_fill_count=len(flatten_fills),
                flatten_error=flatten_error,
                details=safe_details,
            )

        if self._notifier is not None:
            self._notifier.notify_kill_switch(
                mode=self._mode,
                portfolio_name=self._portfolio_name,
                reason=reason,
                triggered_at_ms=now_ms,
                flattened=flattened,
                flatten_fill_count=len(flatten_fills),
                details=safe_details,
            )

        return event


def acknowledge_kill_switch(
    ledger: SQLiteAuditLedger,
    *,
    clock: Clock,
    operator_note: str,
    rebaseline_peak_equity: bool = False,
    logger: StructuredJsonLogger | None = None,
) -> RuntimeLedgerState:
    """Explicitly acknowledge and clear a latched Kill-Switch in the SQLite audit ledger."""
    now_ms = clock.now_ms()
    previous = ledger.load_state()
    cleared = ledger.acknowledge_kill_switch(
        operator_note=operator_note,
        now_ms=now_ms,
        rebaseline_peak_equity=rebaseline_peak_equity,
    )
    if logger is not None:
        logger.warning(
            "kill_switch_acknowledged",
            portfolio_name=cleared.portfolio_name,
            previous_reason=previous.kill_switch_reason if previous is not None else None,
            operator_note=operator_note.strip(),
            rebaseline_peak_equity=rebaseline_peak_equity,
            peak_equity=cleared.peak_equity,
        )
    return cleared
