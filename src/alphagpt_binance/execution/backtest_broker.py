"""Pure-CPU cross-margin compounding BacktestBroker implementing the unified Broker protocol."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from alphagpt_binance.data.models import ContractSpec, MarginBracket
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    BarMarketState,
    CostModelConfig,
    ExecutionError,
    FillRecord,
    FundingEvent,
    FundingSettlementInput,
    LiquidationEvent,
    OrderSide,
    PositionSnapshot,
    RebalanceResult,
    ReconciliationReport,
    compute_dynamic_slippage_frac,
    compute_maintenance_margin,
    quantize_step_size,
)

_QTY_EPS: float = 1e-12


@dataclass(slots=True)
class _MutablePosition:
    symbol: str
    quantity: float
    entry_price: float


@dataclass(frozen=True, slots=True)
class BacktestBrokerConfig:
    """Configuration for cross-margin USDT compounding BacktestBroker replay."""

    initial_equity: float = 10_000.0
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_equity) or self.initial_equity <= 0.0:
            raise ValueError(f"initial_equity must be finite and > 0, got {self.initial_equity!r}")


class BacktestBroker:
    """High-fidelity pure-CPU cross-margin USDT compounding historical replay Broker."""

    def __init__(
        self,
        *,
        specs: Mapping[str, ContractSpec],
        brackets: Mapping[str, Sequence[MarginBracket]] | None = None,
        config: BacktestBrokerConfig | None = None,
    ) -> None:
        if not specs:
            raise ExecutionError("BacktestBroker requires at least one ContractSpec")
        self._config = config if config is not None else BacktestBrokerConfig()
        self._specs: dict[str, ContractSpec] = {
            sym.strip().upper(): spec for sym, spec in specs.items()
        }
        self._brackets: dict[str, tuple[MarginBracket, ...]] = {
            sym.strip().upper(): tuple(sorted(tiers, key=lambda b: (b.notional_floor, b.bracket)))
            for sym, tiers in (brackets or {}).items()
            if tiers
        }

        self._decision_bar_ms: int = 0
        self._wallet_balance: float = float(self._config.initial_equity)
        self._peak_equity: float = float(self._config.initial_equity)
        self._positions: dict[str, _MutablePosition] = {}
        self._market_states: dict[str, BarMarketState] = {}

        self._liquidated: bool = False
        self._liquidation_count: int = 0
        self._liquidation_clearance: float = 0.0

        self._cumulative_fees: float = 0.0
        self._cumulative_slippage_cost: float = 0.0
        self._cumulative_funding_pnl: float = 0.0
        self._cumulative_realized_pnl: float = 0.0

        self._settled_funding_keys: set[tuple[str, int]] = set()
        self._fills: list[FillRecord] = []
        self._funding_events: list[FundingEvent] = []
        self._liquidation_events: list[LiquidationEvent] = []

    @property
    def config(self) -> BacktestBrokerConfig:
        return self._config

    @property
    def fills(self) -> tuple[FillRecord, ...]:
        return tuple(self._fills)

    @property
    def funding_events(self) -> tuple[FundingEvent, ...]:
        return tuple(self._funding_events)

    @property
    def liquidation_events(self) -> tuple[LiquidationEvent, ...]:
        return tuple(self._liquidation_events)

    def get_contract_specs(self) -> Mapping[str, ContractSpec]:
        return MappingProxyType(self._specs)

    def _mark_price_for(self, symbol: str) -> float:
        state = self._market_states.get(symbol)
        if state is not None:
            return state.mark_close
        pos = self._positions.get(symbol)
        if pos is not None:
            return pos.entry_price
        raise ExecutionError(f"No mark price available for contract {symbol!r}")

    def _maint_margin_for(self, symbol: str, abs_notional: float) -> float:
        spec = self._specs.get(symbol)
        fallback_pct = spec.maint_margin_percent if spec is not None else 2.5
        return compute_maintenance_margin(
            abs_notional,
            self._brackets.get(symbol),
            fallback_maint_margin_percent=fallback_pct,
        )

    def _compute_equity_and_mm(
        self,
        mark_prices: Mapping[str, float],
    ) -> tuple[float, float, float]:
        unrealized = 0.0
        total_mm = 0.0
        for sym, pos in self._positions.items():
            mark = mark_prices[sym]
            unrealized += pos.quantity * (mark - pos.entry_price)
            total_mm += self._maint_margin_for(sym, abs(pos.quantity) * mark)
        equity = self._wallet_balance + unrealized
        return equity, unrealized, total_mm

    def _trigger_absorbing_liquidation(
        self,
        *,
        decision_bar_ms: int,
        worst_marks: Mapping[str, float],
        equity_at_trigger: float,
        mm_at_trigger: float,
    ) -> LiquidationEvent:
        closed_fills: list[FillRecord] = []
        for sym in sorted(self._positions):
            pos = self._positions[sym]
            liq_price = worst_marks[sym]
            side: OrderSide = "SELL" if pos.quantity > 0.0 else "BUY"
            qty = abs(pos.quantity)
            signed_qty = -pos.quantity
            realized = pos.quantity * (liq_price - pos.entry_price)
            notional = qty * liq_price
            fee = (
                notional
                * self._config.cost_model.taker_fee_rate
                * self._config.cost_model.cost_multiplier
            )

            self._wallet_balance += realized - fee
            self._cumulative_realized_pnl += realized
            self._cumulative_fees += fee

            fill = FillRecord(
                decision_bar_ms=decision_bar_ms,
                symbol=sym,
                side=side,
                quantity=qty,
                signed_quantity=signed_qty,
                reference_price=liq_price,
                execution_price=liq_price,
                notional=notional,
                fee=fee,
                slippage_cost=0.0,
                realized_pnl=realized,
                reduce_only=True,
                reason="liquidation",
            )
            closed_fills.append(fill)
            self._fills.append(fill)

        self._positions.clear()
        # Absorbing cross-margin liquidation zeroes residual balance into insurance clearance.
        self._liquidation_clearance += self._wallet_balance
        self._wallet_balance = 0.0
        self._liquidated = True
        self._liquidation_count += 1

        event = LiquidationEvent(
            decision_bar_ms=decision_bar_ms,
            equity_at_trigger=equity_at_trigger,
            maintenance_margin_at_trigger=mm_at_trigger,
            worst_mark_prices=MappingProxyType(dict(worst_marks)),
            closed_positions=tuple(closed_fills),
        )
        self._liquidation_events.append(event)
        return event

    def advance_bar(
        self,
        decision_bar_ms: int,
        market_states: Mapping[str, BarMarketState],
    ) -> LiquidationEvent | None:
        """Advance market data to `decision_bar_ms` and check mark-price extreme liquidation."""
        self._decision_bar_ms = int(decision_bar_ms)
        for sym, state in market_states.items():
            self._market_states[sym.strip().upper()] = state

        if self._liquidated:
            return None

        if self._positions:
            worst_marks: dict[str, float] = {}
            for sym, pos in self._positions.items():
                bar_state = self._market_states.get(sym)
                if bar_state is not None and bar_state.decision_bar_ms == self._decision_bar_ms:
                    worst_marks[sym] = (
                        bar_state.mark_low if pos.quantity > 0.0 else bar_state.mark_high
                    )
                else:
                    worst_marks[sym] = self._mark_price_for(sym)

            worst_equity, _worst_upnl, worst_mm = self._compute_equity_and_mm(worst_marks)
            if worst_equity <= worst_mm:
                return self._trigger_absorbing_liquidation(
                    decision_bar_ms=self._decision_bar_ms,
                    worst_marks=worst_marks,
                    equity_at_trigger=worst_equity,
                    mm_at_trigger=worst_mm,
                )

        snap = self.get_account_snapshot()
        if snap.equity > self._peak_equity:
            self._peak_equity = snap.equity
        return None

    def get_positions(self) -> Mapping[str, PositionSnapshot]:
        out: dict[str, PositionSnapshot] = {}
        for sym in sorted(self._positions):
            pos = self._positions[sym]
            mark = self._mark_price_for(sym)
            notional = pos.quantity * mark
            upnl = pos.quantity * (mark - pos.entry_price)
            mm = self._maint_margin_for(sym, abs(notional))
            out[sym] = PositionSnapshot(
                symbol=sym,
                quantity=pos.quantity,
                entry_price=pos.entry_price,
                mark_price=mark,
                notional=notional,
                unrealized_pnl=upnl,
                maintenance_margin=mm,
            )
        return MappingProxyType(out)

    def get_account_snapshot(self) -> AccountSnapshot:
        if self._liquidated:
            return AccountSnapshot(
                decision_bar_ms=self._decision_bar_ms,
                wallet_balance=0.0,
                unrealized_pnl=0.0,
                equity=0.0,
                maintenance_margin=0.0,
                margin_ratio=0.0,
                gross_notional=0.0,
                net_notional=0.0,
                gross_leverage=0.0,
                net_exposure=0.0,
                peak_equity=self._peak_equity,
                drawdown=1.0,
                liquidated=True,
                liquidation_count=self._liquidation_count,
                cumulative_fees=self._cumulative_fees,
                cumulative_slippage_cost=self._cumulative_slippage_cost,
                cumulative_funding_pnl=self._cumulative_funding_pnl,
                cumulative_realized_pnl=self._cumulative_realized_pnl,
            )

        marks = {sym: self._mark_price_for(sym) for sym in self._positions}
        equity, upnl, total_mm = self._compute_equity_and_mm(marks)
        gross_notional = sum(abs(pos.quantity * marks[sym]) for sym, pos in self._positions.items())
        net_notional = sum(pos.quantity * marks[sym] for sym, pos in self._positions.items())

        if equity > 0.0:
            gross_leverage = gross_notional / equity
            net_exposure = net_notional / equity
            margin_ratio = total_mm / equity
        else:
            gross_leverage = 0.0
            net_exposure = 0.0
            margin_ratio = math.inf if self._positions else 0.0

        peak = max(self._peak_equity, equity)
        drawdown = max(0.0, 1.0 - equity / peak) if peak > 0.0 else 0.0

        return AccountSnapshot(
            decision_bar_ms=self._decision_bar_ms,
            wallet_balance=self._wallet_balance,
            unrealized_pnl=upnl,
            equity=equity,
            maintenance_margin=total_mm,
            margin_ratio=margin_ratio,
            gross_notional=gross_notional,
            net_notional=net_notional,
            gross_leverage=gross_leverage,
            net_exposure=net_exposure,
            peak_equity=peak,
            drawdown=drawdown,
            liquidated=False,
            liquidation_count=self._liquidation_count,
            cumulative_fees=self._cumulative_fees,
            cumulative_slippage_cost=self._cumulative_slippage_cost,
            cumulative_funding_pnl=self._cumulative_funding_pnl,
            cumulative_realized_pnl=self._cumulative_realized_pnl,
        )

    def settle_funding(
        self,
        decision_bar_ms: int,
        settlements: Sequence[FundingSettlementInput],
    ) -> tuple[FundingEvent, ...]:
        """Apply Funding Settlement cash flows at mark price with idempotent deduplication."""
        self._decision_bar_ms = int(decision_bar_ms)
        if self._liquidated or not settlements:
            return ()

        events: list[FundingEvent] = []
        for item in settlements:
            sym = item.symbol
            dedup_key = (sym, item.funding_time_ms)
            if dedup_key in self._settled_funding_keys:
                continue
            self._settled_funding_keys.add(dedup_key)

            pos = self._positions.get(sym)
            if pos is None or abs(pos.quantity) <= _QTY_EPS:
                continue

            mark = item.mark_price if item.mark_price is not None else self._mark_price_for(sym)
            notional = pos.quantity * mark
            # Binance USD-M: positive rate -> longs pay shorts; negative -> shorts pay longs.
            cash_flow = -notional * item.funding_rate

            self._wallet_balance += cash_flow
            self._cumulative_funding_pnl += cash_flow

            ev = FundingEvent(
                decision_bar_ms=self._decision_bar_ms,
                funding_time_ms=item.funding_time_ms,
                symbol=sym,
                position_quantity=pos.quantity,
                mark_price=mark,
                notional=notional,
                funding_rate=item.funding_rate,
                funding_interval_hours=item.funding_interval_hours,
                cash_flow=cash_flow,
            )
            events.append(ev)
            self._funding_events.append(ev)

        if events and self._positions:
            marks = {sym: self._mark_price_for(sym) for sym in self._positions}
            eq, _upnl, mm = self._compute_equity_and_mm(marks)
            if eq <= mm:
                self._trigger_absorbing_liquidation(
                    decision_bar_ms=self._decision_bar_ms,
                    worst_marks=marks,
                    equity_at_trigger=eq,
                    mm_at_trigger=mm,
                )
            elif eq > self._peak_equity:
                self._peak_equity = eq
        elif events:
            snap = self.get_account_snapshot()
            if snap.equity > self._peak_equity:
                self._peak_equity = snap.equity

        return tuple(events)

    def _apply_fill(
        self,
        *,
        decision_bar_ms: int,
        symbol: str,
        signed_qty: float,
        reference_price: float,
        execution_price: float,
        reduce_only: bool,
        reason: str,
    ) -> FillRecord:
        qty = abs(signed_qty)
        side: OrderSide = "BUY" if signed_qty > 0.0 else "SELL"
        notional = qty * execution_price
        fee = (
            notional
            * self._config.cost_model.taker_fee_rate
            * self._config.cost_model.cost_multiplier
        )
        slippage_cost = qty * abs(execution_price - reference_price)

        pos = self._positions.get(symbol)
        realized_pnl = 0.0

        if pos is None or abs(pos.quantity) <= _QTY_EPS:
            self._positions[symbol] = _MutablePosition(
                symbol=symbol,
                quantity=signed_qty,
                entry_price=execution_price,
            )
        elif pos.quantity * signed_qty > 0.0:
            new_qty = pos.quantity + signed_qty
            new_entry = (abs(pos.quantity) * pos.entry_price + qty * execution_price) / abs(new_qty)
            pos.quantity = new_qty
            pos.entry_price = new_entry
        else:
            # Reducing or fully closing existing position.
            closed_signed = -signed_qty
            realized_pnl = closed_signed * (execution_price - pos.entry_price)
            new_qty = pos.quantity + signed_qty
            if abs(new_qty) <= _QTY_EPS:
                del self._positions[symbol]
            else:
                pos.quantity = new_qty

        self._wallet_balance += realized_pnl - fee
        self._cumulative_realized_pnl += realized_pnl
        self._cumulative_fees += fee
        self._cumulative_slippage_cost += slippage_cost

        fill = FillRecord(
            decision_bar_ms=decision_bar_ms,
            symbol=symbol,
            side=side,
            quantity=qty,
            signed_quantity=signed_qty,
            reference_price=reference_price,
            execution_price=execution_price,
            notional=notional,
            fee=fee,
            slippage_cost=slippage_cost,
            realized_pnl=realized_pnl,
            reduce_only=reduce_only,
            reason=reason,
        )
        self._fills.append(fill)
        return fill

    def execute_target_exposures(
        self,
        decision_bar_ms: int,
        target_exposures: Mapping[str, float],
        *,
        force_flatten_symbols: Collection[str] = (),
        reason: str = "rebalance",
    ) -> RebalanceResult:
        """Translate target equity-fraction exposures into rounded, slippage-adjusted fills."""
        self._decision_bar_ms = int(decision_bar_ms)
        snap_before = self.get_account_snapshot()
        if self._liquidated or snap_before.equity <= 0.0:
            return RebalanceResult(
                decision_bar_ms=self._decision_bar_ms,
                fills=(),
                skipped_min_notional=(),
                skipped_step_size=(),
                account_after=snap_before,
            )

        ref_equity = snap_before.equity
        force_set = {sym.strip().upper() for sym in force_flatten_symbols if sym.strip()}
        normalized_targets: dict[str, float] = {
            sym.strip().upper(): float(exp) for sym, exp in target_exposures.items()
        }
        for sym in force_set:
            normalized_targets[sym] = 0.0

        fills: list[FillRecord] = []
        skipped_min_notional: list[str] = []
        skipped_step_size: list[str] = []

        for sym in sorted(normalized_targets):
            target_exp = normalized_targets[sym]
            if not math.isfinite(target_exp):
                raise ExecutionError(f"Non-finite target exposure for {sym}: {target_exp!r}")

            spec = self._specs.get(sym)
            if spec is None:
                raise ExecutionError(f"Missing ContractSpec for {sym!r}")

            state = self._market_states.get(sym)
            pos = self._positions.get(sym)
            cur_qty = pos.quantity if pos is not None else 0.0

            if state is None:
                if abs(cur_qty) <= _QTY_EPS and abs(target_exp) <= _QTY_EPS:
                    continue
                raise ExecutionError(f"Missing BarMarketState for {sym!r} at {decision_bar_ms}")

            ref_price = state.close
            sym_reason = "force_flatten" if sym in force_set else reason

            # Case 1: Full close / flatten (exempt from minNotional via reduceOnly).
            if abs(target_exp) <= _QTY_EPS:
                if abs(cur_qty) <= _QTY_EPS:
                    continue
                close_signed = -cur_qty
                slip_frac = compute_dynamic_slippage_frac(
                    abs(close_signed) * ref_price,
                    bar_high=state.high,
                    bar_low=state.low,
                    bar_close=state.close,
                    bar_quote_volume=state.quote_volume,
                    cost_model=self._config.cost_model,
                )
                exec_price = (
                    ref_price * (1.0 + slip_frac)
                    if close_signed > 0.0
                    else ref_price * (1.0 - slip_frac)
                )
                fills.append(
                    self._apply_fill(
                        decision_bar_ms=self._decision_bar_ms,
                        symbol=sym,
                        signed_qty=close_signed,
                        reference_price=ref_price,
                        execution_price=exec_price,
                        reduce_only=True,
                        reason=sym_reason,
                    )
                )
                continue

            raw_target_qty = (target_exp * ref_equity) / ref_price
            target_sign = 1.0 if raw_target_qty > 0.0 else -1.0

            # Case 2: Reversal (opposite signs) -> bilateral close + open legs.
            if abs(cur_qty) > _QTY_EPS and (cur_qty * target_sign < 0.0):
                open_qty = quantize_step_size(abs(raw_target_qty), spec.step_size)
                open_valid = True
                if open_qty <= 0.0 or open_qty < spec.min_qty:
                    open_valid = False
                    skipped_step_size.append(sym)
                elif open_qty * ref_price < spec.min_notional:
                    open_valid = False
                    skipped_min_notional.append(sym)

                total_order_qty = abs(cur_qty) + (open_qty if open_valid else 0.0)
                slip_frac = compute_dynamic_slippage_frac(
                    total_order_qty * ref_price,
                    bar_high=state.high,
                    bar_low=state.low,
                    bar_close=state.close,
                    bar_quote_volume=state.quote_volume,
                    cost_model=self._config.cost_model,
                )
                exec_price = (
                    ref_price * (1.0 + slip_frac)
                    if target_sign > 0.0
                    else ref_price * (1.0 - slip_frac)
                )
                # Leg 1: reduceOnly closing leg
                fills.append(
                    self._apply_fill(
                        decision_bar_ms=self._decision_bar_ms,
                        symbol=sym,
                        signed_qty=-cur_qty,
                        reference_price=ref_price,
                        execution_price=exec_price,
                        reduce_only=True,
                        reason=sym_reason,
                    )
                )
                # Leg 2: opening leg in opposite direction
                if open_valid:
                    fills.append(
                        self._apply_fill(
                            decision_bar_ms=self._decision_bar_ms,
                            symbol=sym,
                            signed_qty=target_sign * open_qty,
                            reference_price=ref_price,
                            execution_price=exec_price,
                            reduce_only=False,
                            reason=sym_reason,
                        )
                    )
                continue

            # Case 3: Opening from flat, increasing, or partially reducing same-side position.
            quantized_target_abs = quantize_step_size(abs(raw_target_qty), spec.step_size)
            quantized_target = target_sign * quantized_target_abs
            delta_signed = quantized_target - cur_qty
            if abs(delta_signed) <= _QTY_EPS:
                continue

            is_reducing = abs(cur_qty) > _QTY_EPS and (cur_qty * delta_signed < 0.0)
            order_qty = quantize_step_size(abs(delta_signed), spec.step_size)
            if is_reducing and abs(abs(delta_signed) - abs(cur_qty)) <= _QTY_EPS:
                order_qty = abs(cur_qty)

            if order_qty <= 0.0 or (not is_reducing and order_qty < spec.min_qty):
                skipped_step_size.append(sym)
                continue

            if not is_reducing and (order_qty * ref_price) < spec.min_notional:
                skipped_min_notional.append(sym)
                continue

            signed_order = order_qty if delta_signed > 0.0 else -order_qty
            slip_frac = compute_dynamic_slippage_frac(
                order_qty * ref_price,
                bar_high=state.high,
                bar_low=state.low,
                bar_close=state.close,
                bar_quote_volume=state.quote_volume,
                cost_model=self._config.cost_model,
            )
            exec_price = (
                ref_price * (1.0 + slip_frac)
                if signed_order > 0.0
                else ref_price * (1.0 - slip_frac)
            )
            fills.append(
                self._apply_fill(
                    decision_bar_ms=self._decision_bar_ms,
                    symbol=sym,
                    signed_qty=signed_order,
                    reference_price=ref_price,
                    execution_price=exec_price,
                    reduce_only=is_reducing,
                    reason=sym_reason,
                )
            )

        snap_after = self.get_account_snapshot()
        if not self._liquidated and snap_after.equity > self._peak_equity:
            self._peak_equity = snap_after.equity

        return RebalanceResult(
            decision_bar_ms=self._decision_bar_ms,
            fills=tuple(fills),
            skipped_min_notional=tuple(skipped_min_notional),
            skipped_step_size=tuple(skipped_step_size),
            account_after=self.get_account_snapshot(),
        )

    def reconcile(self) -> ReconciliationReport:
        """Independently verify wallet balance and position quantity conservation."""
        expected_wallet = (
            self._config.initial_equity
            + self._cumulative_realized_pnl
            + self._cumulative_funding_pnl
            - self._cumulative_fees
            - self._liquidation_clearance
        )
        equity_discrepancy = self._wallet_balance - expected_wallet

        reconstructed_qty: dict[str, float] = {}
        for fill in self._fills:
            reconstructed_qty[fill.symbol] = (
                reconstructed_qty.get(fill.symbol, 0.0) + fill.signed_quantity
            )

        all_syms = set(reconstructed_qty) | set(self._positions)
        pos_discrepancies: dict[str, float] = {}
        for sym in sorted(all_syms):
            actual = self._positions[sym].quantity if sym in self._positions else 0.0
            expected = reconstructed_qty.get(sym, 0.0)
            diff = actual - expected
            if abs(diff) > 1e-9:
                pos_discrepancies[sym] = diff

        in_sync = abs(equity_discrepancy) <= 1e-8 and not pos_discrepancies
        notes: list[str] = []
        if not in_sync:
            if abs(equity_discrepancy) > 1e-8:
                notes.append(f"Wallet conservation discrepancy: {equity_discrepancy:.12g}")
            if pos_discrepancies:
                notes.append(f"Position quantity discrepancies: {pos_discrepancies}")

        return ReconciliationReport(
            decision_bar_ms=self._decision_bar_ms,
            in_sync=in_sync,
            equity_discrepancy=equity_discrepancy,
            position_discrepancies=MappingProxyType(pos_discrepancies),
            notes=tuple(notes),
        )
