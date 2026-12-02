"""Pure-CPU BinanceLiveBroker (Canary Mode & Live Mode) with ADR-0005 preflight & recovery."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from alphagpt_binance.data.models import ContractSpec, DataEndpoints, MarginBracket
from alphagpt_binance.data.sources import fetch_book_tickers, fetch_premium_index
from alphagpt_binance.execution.binance_usdm import (
    BinanceUsdmGateway,
    ExchangeAccountState,
    ExchangeOrderResult,
    make_client_order_id,
)
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    ExecutionError,
    FillReason,
    FillRecord,
    FundingEvent,
    FundingSettlementInput,
    OrderSide,
    PositionSnapshot,
    RebalanceResult,
    ReconciliationReport,
    compute_maintenance_margin,
    quantize_step_size,
)
from alphagpt_binance.execution.ledger import SQLiteAuditLedger
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookNotifier,
)
from alphagpt_binance.runtime.clock import Clock
from alphagpt_binance.runtime.http import HttpTransport

LiveMode = Literal["canary", "live"]


class PreflightViolationError(ExecutionError):
    """Raised when dedicated-account startup preflight (ADR-0005) detects a violation."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations: tuple[str, ...] = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Dedicated-account startup preflight failed ({len(self.violations)} violation(s)): "
            f"{summary}"
        )


class CanaryCapExceededError(ExecutionError):
    """Raised when a Canary Mode opening order exceeds the configured notional ceiling."""

    def __init__(
        self,
        *,
        symbol: str,
        order_notional: float,
        projected_total_notional: float,
        max_order_notional: float,
        max_total_notional: float,
    ) -> None:
        self.symbol = symbol
        self.order_notional = float(order_notional)
        self.projected_total_notional = float(projected_total_notional)
        self.max_order_notional = float(max_order_notional)
        self.max_total_notional = float(max_total_notional)
        super().__init__(
            f"Canary Mode refused order for {symbol}: order_notional={self.order_notional:.2f} "
            f"(cap={self.max_order_notional:.2f}), "
            f"projected_total_notional={self.projected_total_notional:.2f} "
            f"(cap={self.max_total_notional:.2f})"
        )


@dataclass(frozen=True, slots=True)
class LiveBrokerConfig:
    """Configuration for BinanceLiveBroker across Canary Mode and Live Mode."""

    mode: LiveMode = "canary"
    max_bbo_mark_deviation: float = 0.005
    symbol_leverage_cap: int = 3
    canary_max_order_notional: float = 50.0
    canary_max_total_notional: float = 200.0
    reconciliation_qty_tolerance: float = 1e-6
    reconciliation_equity_tolerance_ratio: float = 0.01
    reconciliation_equity_tolerance_usdt: float = 5.0

    def __post_init__(self) -> None:
        if self.mode not in {"canary", "live"}:
            raise ValueError(f"LiveBrokerConfig.mode must be 'canary' or 'live', got {self.mode!r}")
        if not math.isfinite(self.max_bbo_mark_deviation) or self.max_bbo_mark_deviation <= 0.0:
            raise ValueError("LiveBrokerConfig.max_bbo_mark_deviation must be finite and > 0")
        if self.symbol_leverage_cap < 1 or self.symbol_leverage_cap > 125:
            raise ValueError("LiveBrokerConfig.symbol_leverage_cap must be in [1, 125]")
        if (
            not math.isfinite(self.canary_max_order_notional)
            or self.canary_max_order_notional <= 0.0
        ):
            raise ValueError("LiveBrokerConfig.canary_max_order_notional must be finite and > 0")
        if (
            not math.isfinite(self.canary_max_total_notional)
            or self.canary_max_total_notional < self.canary_max_order_notional
        ):
            raise ValueError(
                "LiveBrokerConfig.canary_max_total_notional must be >= canary_max_order_notional"
            )
        if (
            not math.isfinite(self.reconciliation_qty_tolerance)
            or self.reconciliation_qty_tolerance < 0.0
        ):
            raise ValueError("LiveBrokerConfig.reconciliation_qty_tolerance must be >= 0")


@dataclass(frozen=True, slots=True)
class PreflightReport:
    """Audit outcome of ADR-0005 dedicated-account startup verification."""

    passed: bool
    one_way_mode: bool
    cross_margin_verified: bool
    unmanaged_positions: tuple[str, ...]
    configured_leverage: Mapping[str, int]
    violations: tuple[str, ...] = ()
    recovered_in_progress_bar_ms: int | None = None


@dataclass(frozen=True, slots=True)
class SlippageGuardSkip:
    """Record of an order skipped because live BBO vs mark price exceeded the slippage guard."""

    decision_bar_ms: int
    symbol: str
    side: OrderSide
    bbo_price: float
    mark_price: float
    deviation: float
    threshold: float


@dataclass(frozen=True, slots=True)
class _PlannedLeg:
    symbol: str
    side: OrderSide
    quantity: float
    reduce_only: bool
    leg_tag: str
    client_order_id: str
    reference_price: float
    estimated_notional: float
    reason: FillReason


@dataclass(slots=True)
class _LiveOrderAudit:
    fill: FillRecord
    exchange_order_id: str
    client_order_id: str


class BinanceLiveBroker:
    """Unified Broker for Binance USD-M Canary Mode and Live Mode (ADR-0003 & ADR-0005).

    Binance account/position/income endpoints are the single source of truth at startup and on
    every Decision Bar. Local SQLite stores historical peak equity, in-progress rebalance journal,
    Kill-Switch latch, and audit records.
    """

    def __init__(
        self,
        *,
        gateway: BinanceUsdmGateway,
        http: HttpTransport,
        clock: Clock,
        specs: Mapping[str, ContractSpec],
        brackets: Mapping[str, Sequence[MarginBracket]] | None = None,
        endpoints: DataEndpoints | None = None,
        config: LiveBrokerConfig | None = None,
        ledger: SQLiteAuditLedger | None = None,
        logger: StructuredJsonLogger | None = None,
        notifier: WebhookNotifier | None = None,
        on_fill: Callable[[FillRecord, str, str], None] | None = None,
        portfolio_name: str = "live",
    ) -> None:
        self._gateway = gateway
        self._http = http
        self._clock = clock
        self._specs: dict[str, ContractSpec] = {
            sym.strip().upper(): spec for sym, spec in specs.items()
        }
        self._brackets: dict[str, tuple[MarginBracket, ...]] = {
            sym.strip().upper(): tuple(sorted(tiers, key=lambda b: (b.notional_floor, b.bracket)))
            for sym, tiers in (brackets or {}).items()
            if tiers
        }
        self._endpoints = (
            endpoints
            if endpoints is not None
            else DataEndpoints(rest_base_url=gateway.config.rest_base_url)
        )
        self._config = config if config is not None else LiveBrokerConfig()
        self._ledger = ledger
        self._logger = logger
        self._notifier = notifier
        self._on_fill = on_fill
        self._portfolio_name = portfolio_name

        self._preflight_passed: bool = False
        self._decision_bar_ms: int = 0
        self._wallet_balance: float = 0.0
        self._unrealized_pnl: float = 0.0
        self._equity: float = 0.0
        self._maintenance_margin: float = 0.0
        self._peak_equity: float = 0.0
        self._positions: dict[str, PositionSnapshot] = {}
        self._expected_positions: dict[str, float] = {}
        self._expected_wallet_balance: float | None = None
        self._cumulative_fees: float = 0.0
        self._cumulative_slippage_cost: float = 0.0
        self._cumulative_funding_pnl: float = 0.0
        self._cumulative_realized_pnl: float = 0.0
        self._settled_funding_keys: set[tuple[str, int]] = set()
        self._settled_tran_ids: set[str] = set()
        self._last_funding_sync_ms: int = 0
        self._last_slippage_skips: list[SlippageGuardSkip] = []
        self._last_fill_order_ids: list[tuple[str | None, str | None]] = []
        self._all_slippage_skips: list[SlippageGuardSkip] = []
        self._last_exchange_state: ExchangeAccountState | None = None

    @property
    def config(self) -> LiveBrokerConfig:
        return self._config

    @property
    def gateway(self) -> BinanceUsdmGateway:
        return self._gateway

    @property
    def preflight_passed(self) -> bool:
        return self._preflight_passed

    @property
    def last_slippage_skips(self) -> tuple[SlippageGuardSkip, ...]:
        return tuple(self._last_slippage_skips)

    @property
    def all_slippage_skips(self) -> tuple[SlippageGuardSkip, ...]:
        return tuple(self._all_slippage_skips)

    @property
    def last_fill_order_ids(self) -> tuple[tuple[str | None, str | None], ...]:
        return tuple(self._last_fill_order_ids)

    def restore_accounting_state(
        self,
        *,
        decision_bar_ms: int,
        peak_equity: float,
        cumulative_fees: float,
        cumulative_slippage_cost: float,
        cumulative_funding_pnl: float,
        cumulative_realized_pnl: float,
        settled_funding_keys: Collection[tuple[str, int]] = (),
        last_funding_sync_ms: int = 0,
    ) -> None:
        """Restore persisted peak equity and cumulative audit totals from SQLite across restarts."""
        self._decision_bar_ms = max(self._decision_bar_ms, int(decision_bar_ms))
        self._peak_equity = max(self._peak_equity, float(peak_equity))
        self._cumulative_fees = float(cumulative_fees)
        self._cumulative_slippage_cost = float(cumulative_slippage_cost)
        self._cumulative_funding_pnl = float(cumulative_funding_pnl)
        self._cumulative_realized_pnl = float(cumulative_realized_pnl)
        self._settled_funding_keys = {
            (sym.strip().upper(), int(ts)) for sym, ts in settled_funding_keys
        }
        self._last_funding_sync_ms = max(int(last_funding_sync_ms), int(decision_bar_ms))

    def _apply_exchange_state(
        self,
        state: ExchangeAccountState,
        *,
        decision_bar_ms: int | None = None,
        update_expected: bool = False,
    ) -> None:
        self._last_exchange_state = state
        if decision_bar_ms is not None and decision_bar_ms > 0:
            self._decision_bar_ms = int(decision_bar_ms)

        positions: dict[str, PositionSnapshot] = {}
        total_upnl = 0.0
        total_mm = 0.0
        for sym, raw in sorted(state.positions.items()):
            if abs(raw.position_amt) <= 1e-12:
                continue
            mark = raw.mark_price if raw.mark_price > 0.0 else raw.entry_price
            notional = raw.position_amt * mark
            upnl = raw.unrealized_profit
            mm = raw.maint_margin
            if mm <= 0.0:
                spec = self._specs.get(sym)
                fallback_pct = spec.maint_margin_percent if spec is not None else 2.5
                mm = compute_maintenance_margin(
                    abs(notional),
                    self._brackets.get(sym),
                    fallback_maint_margin_percent=fallback_pct,
                )
            positions[sym] = PositionSnapshot(
                symbol=sym,
                quantity=raw.position_amt,
                entry_price=raw.entry_price,
                mark_price=mark,
                notional=notional,
                unrealized_pnl=upnl,
                maintenance_margin=mm,
            )
            total_upnl += upnl
            total_mm += mm

        self._positions = positions
        self._wallet_balance = state.total_wallet_balance
        self._unrealized_pnl = state.total_unrealized_profit if positions else 0.0
        self._equity = self._wallet_balance + self._unrealized_pnl
        self._maintenance_margin = (
            state.total_maint_margin if state.total_maint_margin > 0.0 else total_mm
        )
        if self._equity > self._peak_equity:
            self._peak_equity = self._equity

        if update_expected:
            self._expected_positions = {sym: pos.quantity for sym, pos in positions.items()}
            self._expected_wallet_balance = self._wallet_balance

    def sync_from_exchange(
        self,
        *,
        decision_bar_ms: int | None = None,
        update_expected: bool = False,
    ) -> AccountSnapshot:
        """Pull authoritative balances and open positions from Binance USD-M."""
        state = self._gateway.get_account_state()
        self._apply_exchange_state(
            state,
            decision_bar_ms=decision_bar_ms,
            update_expected=update_expected,
        )
        return self.get_account_snapshot()

    def run_preflight(
        self,
        *,
        symbols: Sequence[str] | None = None,
    ) -> PreflightReport:
        """Verify ADR-0005 dedicated One-Way Cross-Margin account & zero unmanaged positions.

        Refuses startup, submits ZERO orders, logs a structured JSON error (without secrets),
        and dispatches an urgent Webhook alert on any violation.
        """
        tracked_symbols = tuple(
            sorted(
                {sym.strip().upper() for sym in symbols if sym.strip()}
                if symbols is not None
                else set(self._specs.keys())
            )
        )
        violations: list[str] = []
        unmanaged: list[str] = []

        # 1. Verify One-Way Mode (`dualSidePosition is False`).
        is_dual = self._gateway.get_position_mode()
        one_way_ok = not is_dual
        if not one_way_ok:
            violations.append(
                "Account is in Hedge Mode (dualSidePosition=true); "
                "dedicated One-Way Mode is required (ADR-0005)"
            )

        # 2. Fetch authoritative exchange account & positionRisk.
        exchange_state = self._gateway.get_account_state()

        # 3. Verify Cross Margin (reject any ISOLATED position or tracked isolated contract).
        cross_ok = True
        for sym, pos in sorted(exchange_state.positions.items()):
            is_open = abs(pos.position_amt) > 1e-12
            is_tracked = sym in tracked_symbols
            if (is_open or is_tracked) and pos.margin_type == "isolated":
                cross_ok = False
                violations.append(
                    f"Isolated margin mode detected on {sym}; Cross Margin is required (ADR-0005)"
                )

        # 4. Verify zero unmanaged manual positions against SQLite ledger + in-progress journal.
        managed_positions = self._ledger.load_positions() if self._ledger is not None else {}
        in_progress = (
            self._ledger.load_in_progress_rebalance() if self._ledger is not None else None
        )
        in_progress_targets = in_progress.target_exposures if in_progress is not None else {}
        managed_in_progress_syms = {
            sym for sym, exp in in_progress_targets.items() if abs(exp) > 1e-12
        }

        for sym, live_pos in sorted(exchange_state.positions.items()):
            if abs(live_pos.position_amt) <= 1e-12:
                continue
            if in_progress is not None:
                if sym in managed_positions:
                    continue
                if sym in managed_in_progress_syms:
                    target_exp = in_progress_targets[sym]
                    if live_pos.position_amt * target_exp < 0.0:
                        unmanaged.append(sym)
                        violations.append(
                            f"Unmanaged manual position on {sym}: direction conflicts with "
                            f"in-progress rebalance target ({live_pos.position_amt:+.6f} vs "
                            f"target_exposure={target_exp:+.4f})"
                        )
                    continue
                unmanaged.append(sym)
                violations.append(
                    f"Unmanaged manual position detected on {sym} "
                    f"(exchange qty={live_pos.position_amt:+.6f})"
                )
            else:
                if sym not in managed_positions:
                    unmanaged.append(sym)
                    violations.append(
                        f"Unmanaged manual position detected on {sym} "
                        f"(exchange qty={live_pos.position_amt:+.6f}, ledger qty=0)"
                    )
                    continue
                ledger_qty = managed_positions[sym].quantity
                spec = self._specs.get(sym)
                step_tol = (spec.step_size * 0.5) if spec is not None else 0.0
                tol = max(self._config.reconciliation_qty_tolerance, step_tol, 1e-9)
                if abs(live_pos.position_amt - ledger_qty) > tol:
                    unmanaged.append(sym)
                    violations.append(
                        f"Unmanaged manual position drift on {sym} "
                        f"(exchange qty={live_pos.position_amt:+.6f}, ledger qty={ledger_qty:+.6f})"
                    )

        if violations:
            self._preflight_passed = False
            if self._logger is not None:
                self._logger.critical(
                    "preflight_failed",
                    portfolio_name=self._portfolio_name,
                    one_way_mode=one_way_ok,
                    cross_margin_verified=cross_ok,
                    unmanaged_positions=unmanaged,
                    violations=violations,
                )
            if self._notifier is not None:
                self._notifier.notify_alert(
                    mode=self._config.mode,
                    event="preflight_failed",
                    severity="critical",
                    title=f"Startup Preflight Failed ({self._portfolio_name})",
                    summary=" | ".join(violations),
                    fields={
                        "portfolio_name": self._portfolio_name,
                        "one_way_mode": one_way_ok,
                        "cross_margin_verified": cross_ok,
                        "unmanaged_positions": unmanaged,
                        "violations": violations,
                    },
                )
            raise PreflightViolationError(violations)

        # 5. All hard checks passed: configure per-symbol leverage cap on tracked contracts.
        configured_leverage: dict[str, int] = {}
        for sym in tracked_symbols:
            applied = self._gateway.set_leverage(sym, self._config.symbol_leverage_cap)
            configured_leverage[sym] = applied

        # Sync authoritative exchange state as baseline.
        self._apply_exchange_state(exchange_state, update_expected=True)
        self._preflight_passed = True

        if self._logger is not None:
            self._logger.info(
                "preflight_passed",
                portfolio_name=self._portfolio_name,
                symbols=list(tracked_symbols),
                symbol_leverage_cap=self._config.symbol_leverage_cap,
                equity=self._equity,
                recovered_in_progress_bar_ms=(
                    in_progress.decision_bar_ms if in_progress is not None else None
                ),
            )

        return PreflightReport(
            passed=True,
            one_way_mode=True,
            cross_margin_verified=True,
            unmanaged_positions=(),
            configured_leverage=MappingProxyType(configured_leverage),
            violations=(),
            recovered_in_progress_bar_ms=(
                in_progress.decision_bar_ms if in_progress is not None else None
            ),
        )

    def get_account_snapshot(self) -> AccountSnapshot:
        """Return the latest authoritative cross-margin USDT account state."""
        gross_notional = sum(abs(p.notional) for p in self._positions.values())
        net_notional = sum(p.notional for p in self._positions.values())
        equity = self._equity
        gross_leverage = (gross_notional / equity) if equity > 0.0 else 0.0
        net_exposure = (net_notional / equity) if equity > 0.0 else 0.0
        margin_ratio = (
            (self._maintenance_margin / equity)
            if equity > 0.0
            else (math.inf if self._maintenance_margin > 0.0 else 0.0)
        )
        peak = max(self._peak_equity, equity)
        drawdown = max(0.0, 1.0 - equity / peak) if peak > 0.0 else 0.0
        return AccountSnapshot(
            decision_bar_ms=self._decision_bar_ms,
            wallet_balance=self._wallet_balance,
            unrealized_pnl=self._unrealized_pnl,
            equity=equity,
            maintenance_margin=self._maintenance_margin,
            margin_ratio=margin_ratio,
            gross_notional=gross_notional,
            net_notional=net_notional,
            gross_leverage=gross_leverage,
            net_exposure=net_exposure,
            peak_equity=peak,
            drawdown=drawdown,
            liquidated=False,
            liquidation_count=0,
            cumulative_fees=self._cumulative_fees,
            cumulative_slippage_cost=self._cumulative_slippage_cost,
            cumulative_funding_pnl=self._cumulative_funding_pnl,
            cumulative_realized_pnl=self._cumulative_realized_pnl,
        )

    def get_positions(self) -> Mapping[str, PositionSnapshot]:
        """Return authoritative open positions keyed by contract name."""
        return MappingProxyType(dict(self._positions))

    def get_contract_specs(self) -> Mapping[str, ContractSpec]:
        """Return contract trading rules keyed by contract name."""
        return MappingProxyType(dict(self._specs))

    def settle_funding(
        self,
        decision_bar_ms: int,
        settlements: Sequence[FundingSettlementInput],
    ) -> tuple[FundingEvent, ...]:
        """Pull authoritative `FUNDING_FEE` income records from Binance and deduplicate."""
        bar_ms = int(decision_bar_ms)
        self._decision_bar_ms = max(self._decision_bar_ms, bar_ms)
        rate_hints: dict[tuple[str, int], FundingSettlementInput] = {
            (item.symbol, int(item.funding_time_ms)): item for item in settlements
        }
        start_ms = max(0, self._last_funding_sync_ms - 8 * 3_600_000)
        records = self._gateway.get_funding_income(start_time_ms=start_ms, end_time_ms=bar_ms)

        new_events: list[FundingEvent] = []
        for rec in records:
            dedup_key = (rec.symbol, rec.time_ms)
            if dedup_key in self._settled_funding_keys or (
                rec.tran_id and rec.tran_id in self._settled_tran_ids
            ):
                continue
            self._settled_funding_keys.add(dedup_key)
            if rec.tran_id:
                self._settled_tran_ids.add(rec.tran_id)

            hint = rate_hints.get(dedup_key)
            pos = self._positions.get(rec.symbol)
            spec = self._specs.get(rec.symbol)
            mark_px = (
                hint.mark_price
                if (hint is not None and hint.mark_price is not None)
                else (pos.mark_price if pos is not None else 0.0)
            )
            qty = pos.quantity if pos is not None else 0.0
            notional = qty * mark_px
            funding_rate = hint.funding_rate if hint is not None else 0.0
            interval_h = (
                hint.funding_interval_hours
                if hint is not None
                else (spec.funding_interval_hours if spec is not None else 8)
            )

            self._cumulative_funding_pnl += rec.income
            if self._expected_wallet_balance is not None:
                self._expected_wallet_balance += rec.income

            new_events.append(
                FundingEvent(
                    decision_bar_ms=bar_ms,
                    funding_time_ms=rec.time_ms,
                    symbol=rec.symbol,
                    position_quantity=qty,
                    mark_price=mark_px,
                    notional=notional,
                    funding_rate=funding_rate,
                    funding_interval_hours=interval_h,
                    cash_flow=rec.income,
                )
            )

        self._last_funding_sync_ms = max(self._last_funding_sync_ms, bar_ms)
        return tuple(new_events)

    def _plan_legs_for_symbol(
        self,
        *,
        decision_bar_ms: int,
        symbol: str,
        target_exp: float,
        cur_qty: float,
        ref_equity: float,
        ref_price: float,
        spec: ContractSpec,
        is_forced_flatten: bool,
        reason: FillReason,
    ) -> tuple[list[_PlannedLeg], bool, bool]:
        """Compute quantized legs with exact BacktestBroker/DryRunBroker semantics."""
        if not math.isfinite(target_exp):
            raise ExecutionError(f"Non-finite target exposure for {symbol}: {target_exp!r}")
        if is_forced_flatten:
            target_exp = 0.0

        legs: list[_PlannedLeg] = []
        skipped_step = False
        skipped_min_notional = False

        # Case 1: Flatten to zero (`reduceOnly=True`, exempt from minNotional).
        if abs(target_exp) <= 1e-12:
            if abs(cur_qty) > 1e-12:
                side: OrderSide = "SELL" if cur_qty > 0.0 else "BUY"
                leg_reason: FillReason = "force_flatten" if is_forced_flatten else reason
                qty = abs(cur_qty)
                legs.append(
                    _PlannedLeg(
                        symbol=symbol,
                        side=side,
                        quantity=qty,
                        reduce_only=True,
                        leg_tag="close",
                        client_order_id=make_client_order_id(
                            decision_bar_ms=decision_bar_ms, symbol=symbol, leg="close"
                        ),
                        reference_price=ref_price,
                        estimated_notional=qty * ref_price,
                        reason=leg_reason,
                    )
                )
            return legs, skipped_step, skipped_min_notional

        raw_target_qty = (target_exp * ref_equity) / ref_price
        target_sign = 1.0 if raw_target_qty > 0.0 else -1.0

        # Case 2: Reversal (split into reduceOnly close leg + open leg).
        if abs(cur_qty) > 1e-12 and (cur_qty * target_sign < 0.0):
            close_side: OrderSide = "SELL" if cur_qty > 0.0 else "BUY"
            close_qty = abs(cur_qty)
            legs.append(
                _PlannedLeg(
                    symbol=symbol,
                    side=close_side,
                    quantity=close_qty,
                    reduce_only=True,
                    leg_tag="close",
                    client_order_id=make_client_order_id(
                        decision_bar_ms=decision_bar_ms, symbol=symbol, leg="close"
                    ),
                    reference_price=ref_price,
                    estimated_notional=close_qty * ref_price,
                    reason=reason,
                )
            )
            open_qty = quantize_step_size(abs(raw_target_qty), spec.step_size)
            if open_qty <= 0.0 or open_qty < spec.min_qty - 1e-12:
                skipped_step = True
            elif open_qty * ref_price < spec.min_notional - 1e-9:
                skipped_min_notional = True
            else:
                open_side: OrderSide = "BUY" if target_sign > 0.0 else "SELL"
                legs.append(
                    _PlannedLeg(
                        symbol=symbol,
                        side=open_side,
                        quantity=open_qty,
                        reduce_only=False,
                        leg_tag="open",
                        client_order_id=make_client_order_id(
                            decision_bar_ms=decision_bar_ms, symbol=symbol, leg="open"
                        ),
                        reference_price=ref_price,
                        estimated_notional=open_qty * ref_price,
                        reason=reason,
                    )
                )
            return legs, skipped_step, skipped_min_notional

        # Case 3: Same-side open, add, or partial reduction.
        quantized_abs_target = quantize_step_size(abs(raw_target_qty), spec.step_size)
        if quantized_abs_target <= 0.0 or quantized_abs_target < spec.min_qty - 1e-12:
            if abs(cur_qty) <= 1e-12:
                skipped_step = True
                return legs, skipped_step, skipped_min_notional
            quantized_target_qty = 0.0
        else:
            quantized_target_qty = target_sign * quantized_abs_target

        delta_qty = quantized_target_qty - cur_qty
        if abs(delta_qty) <= 1e-12:
            return legs, skipped_step, skipped_min_notional

        is_reducing = abs(cur_qty) > 1e-12 and (abs(quantized_target_qty) < abs(cur_qty) - 1e-12)
        if abs(quantized_target_qty) <= 1e-12 and is_reducing:
            order_qty = abs(cur_qty)
        else:
            order_qty = quantize_step_size(abs(delta_qty), spec.step_size)

        if order_qty <= 0.0 or (not is_reducing and order_qty < spec.min_qty - 1e-12):
            skipped_step = True
            return legs, skipped_step, skipped_min_notional

        est_notional = order_qty * ref_price
        if not is_reducing and est_notional < spec.min_notional - 1e-9:
            skipped_min_notional = True
            return legs, skipped_step, skipped_min_notional

        order_side: OrderSide = "BUY" if delta_qty > 0.0 else "SELL"
        leg_tag = "red" if is_reducing else "open"
        legs.append(
            _PlannedLeg(
                symbol=symbol,
                side=order_side,
                quantity=order_qty,
                reduce_only=is_reducing,
                leg_tag=leg_tag,
                client_order_id=make_client_order_id(
                    decision_bar_ms=decision_bar_ms, symbol=symbol, leg=leg_tag
                ),
                reference_price=ref_price,
                estimated_notional=est_notional,
                reason=reason,
            )
        )
        return legs, skipped_step, skipped_min_notional

    def _convert_exchange_order_to_fill(
        self,
        *,
        decision_bar_ms: int,
        order: ExchangeOrderResult,
        reference_price: float,
        reason: FillReason,
    ) -> FillRecord:
        exec_qty = order.executed_qty if order.executed_qty > 0.0 else order.orig_qty
        exec_px = order.avg_price if order.avg_price > 0.0 else reference_price
        notional = order.cum_quote if order.cum_quote > 0.0 else exec_qty * exec_px
        signed_qty = exec_qty if order.side == "BUY" else -exec_qty
        if order.side == "BUY":
            slippage_cost = max(0.0, (exec_px - reference_price) * exec_qty)
        else:
            slippage_cost = max(0.0, (reference_price - exec_px) * exec_qty)
        return FillRecord(
            decision_bar_ms=decision_bar_ms,
            symbol=order.symbol,
            side=order.side,
            quantity=exec_qty,
            signed_quantity=signed_qty,
            reference_price=reference_price,
            execution_price=exec_px,
            notional=notional,
            fee=order.commission,
            slippage_cost=slippage_cost,
            realized_pnl=order.realized_pnl,
            reduce_only=order.reduce_only,
            reason=reason,
        )

    def execute_target_exposures(
        self,
        decision_bar_ms: int,
        target_exposures: Mapping[str, float],
        *,
        force_flatten_symbols: Collection[str] = (),
        reason: FillReason = "rebalance",
        recovering_in_progress: bool = False,
    ) -> RebalanceResult:
        """Translate target exposures into slippage-guarded market orders on Binance USD-M."""
        bar_ms = int(decision_bar_ms)
        self._decision_bar_ms = max(self._decision_bar_ms, bar_ms)
        self._last_slippage_skips = []
        self._last_fill_order_ids = []

        # 1. Refresh authoritative account & positions from exchange before computing deltas.
        snap_before = self.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=True)
        ref_equity = snap_before.equity
        if ref_equity <= 0.0:
            raise ExecutionError(
                f"Cannot execute rebalance at Decision Bar {bar_ms}: equity={ref_equity}"
            )

        force_set = {s.strip().upper() for s in force_flatten_symbols}
        normalized_targets: dict[str, float] = {
            sym.strip().upper(): float(exp) for sym, exp in target_exposures.items()
        }
        all_symbols = sorted(set(normalized_targets.keys()) | set(self._positions.keys()))

        # 2. Fetch live BBO and mark prices once across involved contracts for planning + guard.
        query_syms = [sym for sym in all_symbols if sym in self._specs]
        live_bbo = (
            fetch_book_tickers(self._http, self._endpoints, symbols=query_syms)
            if query_syms
            else {}
        )
        live_premium = (
            fetch_premium_index(self._http, self._endpoints, symbols=query_syms)
            if query_syms
            else {}
        )

        recorded_cids: set[str] = (
            self._ledger.load_fill_client_order_ids(decision_bar_ms=bar_ms)
            if (self._ledger is not None and recovering_in_progress)
            else set()
        )

        # 3. Plan quantized legs per contract.
        planned_legs: list[_PlannedLeg] = []
        skipped_min_notional: list[str] = []
        skipped_step_size: list[str] = []

        for sym in all_symbols:
            if sym not in self._specs:
                raise ExecutionError(f"Unknown contract {sym!r} in BinanceLiveBroker specs")
            spec = self._specs[sym]
            cur_pos = self._positions.get(sym)
            cur_qty = cur_pos.quantity if cur_pos is not None else 0.0
            target_exp = normalized_targets.get(sym, 0.0)
            is_forced = sym in force_set

            prem = live_premium.get(sym)
            bbo = live_bbo.get(sym)
            if prem is not None and prem.mark_price > 0.0:
                ref_price = prem.mark_price
            elif bbo is not None:
                ref_price = 0.5 * (bbo.bid_price + bbo.ask_price)
            elif cur_pos is not None and cur_pos.mark_price > 0.0:
                ref_price = cur_pos.mark_price
            else:
                raise ExecutionError(
                    f"Missing live mark/BBO price for {sym} at Decision Bar {bar_ms}"
                )

            # During mid-rebalance crash recovery, check whether this contract's opening/reduction
            # leg for `bar_ms` was already FILLED before the crash (either recorded in SQLite or
            # authoritative on Binance via deterministic `origClientOrderId`).
            if recovering_in_progress and not is_forced and abs(target_exp) > 1e-12:
                open_cid = make_client_order_id(decision_bar_ms=bar_ms, symbol=sym, leg="open")
                already_done = open_cid in recorded_cids
                if not already_done:
                    existing_order = self._gateway.query_order(symbol=sym, client_order_id=open_cid)
                    if existing_order is not None and existing_order.status == "FILLED":
                        already_done = True
                        if self._on_fill is not None:
                            recovered_fill = self._convert_exchange_order_to_fill(
                                decision_bar_ms=bar_ms,
                                order=existing_order,
                                reference_price=ref_price,
                                reason=reason,
                            )
                            self._on_fill(
                                recovered_fill,
                                existing_order.order_id,
                                existing_order.client_order_id,
                            )
                if already_done:
                    continue

            sym_legs, s_step, s_min_not = self._plan_legs_for_symbol(
                decision_bar_ms=bar_ms,
                symbol=sym,
                target_exp=target_exp,
                cur_qty=cur_qty,
                ref_equity=ref_equity,
                ref_price=ref_price,
                spec=spec,
                is_forced_flatten=is_forced,
                reason=reason,
            )
            if s_step:
                skipped_step_size.append(sym)
            if s_min_not:
                skipped_min_notional.append(sym)
            planned_legs.extend(sym_legs)

        # 4. Enforce Canary Mode hard notional caps BEFORE submitting opening legs.
        if self._config.mode == "canary":
            running_positions = {sym: pos.quantity for sym, pos in self._positions.items()}
            for leg in planned_legs:
                if leg.reduce_only:
                    delta = leg.quantity if leg.side == "BUY" else -leg.quantity
                    running_positions[leg.symbol] = running_positions.get(leg.symbol, 0.0) + delta
                    continue
                delta = leg.quantity if leg.side == "BUY" else -leg.quantity
                projected_positions = dict(running_positions)
                projected_positions[leg.symbol] = projected_positions.get(leg.symbol, 0.0) + delta
                projected_total = 0.0
                for p_sym, p_qty in projected_positions.items():
                    if abs(p_qty) <= 1e-12:
                        continue
                    p_mark = (
                        live_premium[p_sym].mark_price
                        if p_sym in live_premium
                        else (
                            self._positions[p_sym].mark_price
                            if p_sym in self._positions
                            else leg.reference_price
                        )
                    )
                    projected_total += abs(p_qty) * p_mark

                if (
                    leg.estimated_notional > self._config.canary_max_order_notional + 1e-9
                    or projected_total > self._config.canary_max_total_notional + 1e-9
                ):
                    if self._logger is not None:
                        self._logger.error(
                            "canary_cap_exceeded",
                            portfolio_name=self._portfolio_name,
                            decision_bar_ms=bar_ms,
                            symbol=leg.symbol,
                            order_notional=leg.estimated_notional,
                            max_order_notional=self._config.canary_max_order_notional,
                            projected_total_notional=projected_total,
                            max_total_notional=self._config.canary_max_total_notional,
                        )
                    if self._notifier is not None:
                        self._notifier.notify_alert(
                            mode="canary",
                            event="canary_cap_exceeded",
                            severity="critical",
                            title=f"Canary Mode Notional Cap Exceeded ({leg.symbol})",
                            summary=(
                                f"Refused {leg.side} {leg.symbol}: order_notional="
                                f"{leg.estimated_notional:.2f} (cap="
                                f"{self._config.canary_max_order_notional:.2f}), "
                                f"projected_total={projected_total:.2f} (cap="
                                f"{self._config.canary_max_total_notional:.2f})"
                            ),
                            fields={
                                "decision_bar_ms": bar_ms,
                                "symbol": leg.symbol,
                                "order_notional": leg.estimated_notional,
                                "max_order_notional": self._config.canary_max_order_notional,
                                "projected_total_notional": projected_total,
                                "max_total_notional": self._config.canary_max_total_notional,
                            },
                        )
                    raise CanaryCapExceededError(
                        symbol=leg.symbol,
                        order_notional=leg.estimated_notional,
                        projected_total_notional=projected_total,
                        max_order_notional=self._config.canary_max_order_notional,
                        max_total_notional=self._config.canary_max_total_notional,
                    )
                running_positions = projected_positions

        # 5. Execute each planned leg with live BBO vs Mark slippage guard.
        executed_audits: list[_LiveOrderAudit] = []
        slippage_skipped_symbols: set[str] = set()

        for leg in planned_legs:
            if leg.symbol in slippage_skipped_symbols and not leg.reduce_only:
                # If the close leg of a reversal was skipped by the slippage guard, do not open.
                continue

            if reason != "kill_switch":
                bbo = live_bbo.get(leg.symbol)
                prem = live_premium.get(leg.symbol)
                if bbo is not None and prem is not None and prem.mark_price > 0.0:
                    exec_bbo = bbo.ask_price if leg.side == "BUY" else bbo.bid_price
                    deviation = abs(exec_bbo - prem.mark_price) / prem.mark_price
                    if deviation > self._config.max_bbo_mark_deviation:
                        skip = SlippageGuardSkip(
                            decision_bar_ms=bar_ms,
                            symbol=leg.symbol,
                            side=leg.side,
                            bbo_price=exec_bbo,
                            mark_price=prem.mark_price,
                            deviation=deviation,
                            threshold=self._config.max_bbo_mark_deviation,
                        )
                        self._last_slippage_skips.append(skip)
                        self._all_slippage_skips.append(skip)
                        slippage_skipped_symbols.add(leg.symbol)
                        if self._logger is not None:
                            self._logger.warning(
                                "slippage_guard_skipped",
                                portfolio_name=self._portfolio_name,
                                decision_bar_ms=bar_ms,
                                symbol=leg.symbol,
                                side=leg.side,
                                bbo_price=exec_bbo,
                                mark_price=prem.mark_price,
                                deviation=deviation,
                                threshold=self._config.max_bbo_mark_deviation,
                            )
                        if self._notifier is not None:
                            self._notifier.notify_alert(
                                mode=self._config.mode,
                                event="slippage_guard_skipped",
                                severity="warning",
                                title=f"Slippage Guard Skipped {leg.symbol}",
                                summary=(
                                    f"Skipped {leg.side} {leg.symbol}: BBO {exec_bbo:.4f} vs "
                                    f"mark {prem.mark_price:.4f} deviation "
                                    f"{deviation * 100.0:.3f}% > "
                                    f"{self._config.max_bbo_mark_deviation * 100.0:.3f}%"
                                ),
                                fields={
                                    "decision_bar_ms": bar_ms,
                                    "symbol": leg.symbol,
                                    "side": leg.side,
                                    "bbo_price": exec_bbo,
                                    "mark_price": prem.mark_price,
                                    "deviation": deviation,
                                    "threshold": self._config.max_bbo_mark_deviation,
                                },
                            )
                        continue

            order_res = self._gateway.submit_market_order(
                symbol=leg.symbol,
                side=leg.side,
                quantity=leg.quantity,
                reduce_only=leg.reduce_only,
                client_order_id=leg.client_order_id,
            )
            fill = self._convert_exchange_order_to_fill(
                decision_bar_ms=bar_ms,
                order=order_res,
                reference_price=leg.reference_price,
                reason=leg.reason,
            )
            self._cumulative_fees += fill.fee
            self._cumulative_slippage_cost += fill.slippage_cost
            self._cumulative_realized_pnl += fill.realized_pnl

            # Update expected positions and expected wallet balance for post-rebalance reconcile().
            prev_exp_qty = self._expected_positions.get(leg.symbol, 0.0)
            next_exp_qty = prev_exp_qty + fill.signed_quantity
            if abs(next_exp_qty) <= 1e-12:
                self._expected_positions.pop(leg.symbol, None)
            else:
                self._expected_positions[leg.symbol] = next_exp_qty
            if self._expected_wallet_balance is not None:
                self._expected_wallet_balance += fill.realized_pnl - fill.fee

            executed_audits.append(
                _LiveOrderAudit(
                    fill=fill,
                    exchange_order_id=order_res.order_id,
                    client_order_id=order_res.client_order_id,
                )
            )
            if self._on_fill is not None:
                self._on_fill(fill, order_res.order_id, order_res.client_order_id)

        # 6. Refresh authoritative exchange state (do NOT overwrite expected positions so
        #    reconcile() can verify Binance matches our executed fills!).
        snap_after = self.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=False)
        fills_tuple = tuple(audit.fill for audit in executed_audits)
        self._last_fill_order_ids = [
            (audit.exchange_order_id or None, audit.client_order_id or None)
            for audit in executed_audits
        ]

        return RebalanceResult(
            decision_bar_ms=bar_ms,
            fills=fills_tuple,
            skipped_min_notional=tuple(skipped_min_notional),
            skipped_step_size=tuple(skipped_step_size),
            account_after=snap_after,
        )

    def reconcile(self) -> ReconciliationReport:
        """Verify live Binance account and position state against expected post-fill state."""
        self.sync_from_exchange(update_expected=False)
        notes: list[str] = []
        pos_discrepancies: dict[str, float] = {}

        all_syms = sorted(set(self._positions.keys()) | set(self._expected_positions.keys()))
        for sym in all_syms:
            live_qty = self._positions[sym].quantity if sym in self._positions else 0.0
            exp_qty = self._expected_positions.get(sym, 0.0)
            diff = live_qty - exp_qty
            if abs(diff) > self._config.reconciliation_qty_tolerance:
                pos_discrepancies[sym] = diff
                notes.append(
                    f"Position mismatch on {sym}: exchange={live_qty:+.8f} vs "
                    f"expected={exp_qty:+.8f} (diff={diff:+.8f})"
                )

        equity_discrepancy = 0.0
        if self._expected_wallet_balance is not None:
            equity_discrepancy = self._wallet_balance - self._expected_wallet_balance
            tol = max(
                self._config.reconciliation_equity_tolerance_usdt,
                self._config.reconciliation_equity_tolerance_ratio * max(abs(self._equity), 1.0),
            )
            if abs(equity_discrepancy) > tol:
                notes.append(
                    f"Wallet balance mismatch: exchange={self._wallet_balance:.4f} vs "
                    f"expected={self._expected_wallet_balance:.4f} "
                    f"(diff={equity_discrepancy:+.4f})"
                )
            else:
                equity_discrepancy = 0.0

        in_sync = (not pos_discrepancies) and (abs(equity_discrepancy) <= 1e-12)
        return ReconciliationReport(
            decision_bar_ms=self._decision_bar_ms,
            in_sync=in_sync,
            equity_discrepancy=equity_discrepancy,
            position_discrepancies=MappingProxyType(pos_discrepancies),
            notes=tuple(notes),
        )
