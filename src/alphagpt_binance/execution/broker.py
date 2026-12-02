"""Pure-CPU unified Broker protocol, value types, exchange filters, and cost model."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Literal, Protocol, runtime_checkable

from alphagpt_binance.data.models import ContractSpec, MarginBracket

OrderSide = Literal["BUY", "SELL"]
FillReason = Literal["rebalance", "force_flatten", "kill_switch", "liquidation"]
OrderLegTag = Literal["close", "open", "red"]

_PLAN_QTY_EPS: float = 1e-12


class ExecutionError(RuntimeError):
    """Base error for Broker execution, filters, and accounting."""


@dataclass(frozen=True, slots=True)
class BarMarketState:
    """Market state for one USD-M contract at a closed Decision Bar."""

    decision_bar_ms: int
    open_time_ms: int
    close: float
    high: float
    low: float
    quote_volume: float
    mark_close: float
    mark_high: float
    mark_low: float

    def __post_init__(self) -> None:
        for name in ("close", "high", "low", "mark_close", "mark_high", "mark_low"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"BarMarketState.{name} must be finite and > 0, got {val!r}")
        if self.high < self.low:
            raise ValueError(f"BarMarketState.high ({self.high}) < low ({self.low})")
        if self.mark_high < self.mark_low:
            raise ValueError(
                f"BarMarketState.mark_high ({self.mark_high}) < mark_low ({self.mark_low})"
            )


@dataclass(frozen=True, slots=True)
class FundingSettlementInput:
    """One scheduled Funding Settlement event to apply on a contract."""

    funding_time_ms: int
    symbol: str
    funding_rate: float
    funding_interval_hours: int
    mark_price: float | None = None

    def __post_init__(self) -> None:
        cleaned = self.symbol.strip().upper()
        if not cleaned:
            raise ValueError("FundingSettlementInput.symbol must be non-empty")
        if not math.isfinite(self.funding_rate):
            raise ValueError(f"funding_rate must be finite, got {self.funding_rate!r}")
        if self.funding_interval_hours < 1:
            raise ValueError(
                f"funding_interval_hours must be >= 1, got {self.funding_interval_hours!r}"
            )
        if self.mark_price is not None and (
            not math.isfinite(self.mark_price) or self.mark_price <= 0.0
        ):
            raise ValueError(f"mark_price must be > 0 or None, got {self.mark_price!r}")
        object.__setattr__(self, "symbol", cleaned)


@dataclass(frozen=True, slots=True)
class CostModelConfig:
    """Taker fee and volatility/liquidity-scaled dynamic slippage configuration."""

    taker_fee_rate: float = 0.0005
    base_slippage_bps: float = 1.0
    volatility_slippage_coeff: float = 0.02
    liquidity_slippage_coeff: float = 0.01
    max_slippage_frac: float = 0.05
    fallback_slippage_bps: float = 10.0
    min_quote_volume_usdt: float = 1_000.0
    cost_multiplier: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "taker_fee_rate",
            "base_slippage_bps",
            "volatility_slippage_coeff",
            "liquidity_slippage_coeff",
            "max_slippage_frac",
            "fallback_slippage_bps",
            "cost_multiplier",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"CostModelConfig.{name} must be finite and >= 0, got {val!r}")
        if not math.isfinite(self.min_quote_volume_usdt) or self.min_quote_volume_usdt <= 0.0:
            raise ValueError(
                f"min_quote_volume_usdt must be finite and > 0, got {self.min_quote_volume_usdt!r}"
            )


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    """Point-in-time snapshot of an open USD-M perpetual contract position."""

    symbol: str
    quantity: float
    entry_price: float
    mark_price: float
    notional: float
    unrealized_pnl: float
    maintenance_margin: float


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    """Point-in-time cross-margin USDT account state."""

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
    liquidated: bool
    liquidation_count: int
    cumulative_fees: float
    cumulative_slippage_cost: float
    cumulative_funding_pnl: float
    cumulative_realized_pnl: float


@dataclass(frozen=True, slots=True)
class FillRecord:
    """Executed market order fill recorded by a Broker."""

    decision_bar_ms: int
    symbol: str
    side: OrderSide
    quantity: float
    signed_quantity: float
    reference_price: float
    execution_price: float
    notional: float
    fee: float
    slippage_cost: float
    realized_pnl: float
    reduce_only: bool
    reason: FillReason


@dataclass(frozen=True, slots=True)
class FundingEvent:
    """Settled Funding Settlement cash flow on an open perpetual contract position."""

    decision_bar_ms: int
    funding_time_ms: int
    symbol: str
    position_quantity: float
    mark_price: float
    notional: float
    funding_rate: float
    funding_interval_hours: int
    cash_flow: float


@dataclass(frozen=True, slots=True)
class LiquidationEvent:
    """Absorbing cross-margin liquidation event triggered at mark-price extremes."""

    decision_bar_ms: int
    equity_at_trigger: float
    maintenance_margin_at_trigger: float
    worst_mark_prices: Mapping[str, float]
    closed_positions: tuple[FillRecord, ...]


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Account and position conservation/reconciliation audit result."""

    decision_bar_ms: int
    in_sync: bool
    equity_discrepancy: float
    position_discrepancies: Mapping[str, float]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RebalanceResult:
    """Outcome of translating target exposures into Broker fills on one Decision Bar."""

    decision_bar_ms: int
    fills: tuple[FillRecord, ...]
    skipped_min_notional: tuple[str, ...]
    skipped_step_size: tuple[str, ...]
    account_after: AccountSnapshot
    fill_order_ids: tuple[tuple[str | None, str | None], ...] = ()


@dataclass(frozen=True, slots=True)
class PlannedOrderLeg:
    """One exchange-filter-quantized order leg produced from a target exposure delta."""

    symbol: str
    side: OrderSide
    quantity: float
    signed_quantity: float
    reduce_only: bool
    leg_tag: OrderLegTag
    reference_price: float
    estimated_notional: float
    reason: FillReason


@dataclass(frozen=True, slots=True)
class SymbolLegPlan:
    """Quantized order leg plan and filter skip flags for one contract on a Decision Bar."""

    legs: tuple[PlannedOrderLeg, ...]
    skipped_step_size: bool = False
    skipped_min_notional: bool = False


def plan_target_exposure_legs(
    *,
    symbol: str,
    target_exposure: float,
    current_quantity: float,
    reference_equity: float,
    reference_price: float,
    spec: ContractSpec,
    is_forced_flatten: bool = False,
    reason: FillReason = "rebalance",
) -> SymbolLegPlan:
    """Plan quantized flatten, two-leg reversal, or same-side delta legs across all Brokers."""
    if not math.isfinite(target_exposure):
        raise ExecutionError(f"Non-finite target exposure for {symbol}: {target_exposure!r}")
    if not math.isfinite(reference_equity) or reference_equity <= 0.0:
        raise ExecutionError(
            f"reference_equity must be finite and > 0 for {symbol}, got {reference_equity!r}"
        )
    if not math.isfinite(reference_price) or reference_price <= 0.0:
        raise ExecutionError(
            f"reference_price must be finite and > 0 for {symbol}, got {reference_price!r}"
        )

    clean_sym = symbol.strip().upper()
    effective_target = 0.0 if is_forced_flatten else float(target_exposure)
    cur_qty = float(current_quantity)
    sym_reason: FillReason = (
        "force_flatten" if (is_forced_flatten and reason == "rebalance") else reason
    )

    # Case 1: Full close / flatten (exempt from minNotional via reduceOnly).
    if abs(effective_target) <= _PLAN_QTY_EPS:
        if abs(cur_qty) <= _PLAN_QTY_EPS:
            return SymbolLegPlan(legs=())
        close_signed = -cur_qty
        close_qty = abs(cur_qty)
        close_side: OrderSide = "BUY" if close_signed > 0.0 else "SELL"
        return SymbolLegPlan(
            legs=(
                PlannedOrderLeg(
                    symbol=clean_sym,
                    side=close_side,
                    quantity=close_qty,
                    signed_quantity=close_signed,
                    reduce_only=True,
                    leg_tag="close",
                    reference_price=reference_price,
                    estimated_notional=close_qty * reference_price,
                    reason=sym_reason,
                ),
            )
        )

    raw_target_qty = (effective_target * reference_equity) / reference_price
    target_sign = 1.0 if raw_target_qty > 0.0 else -1.0

    # Case 2: Reversal (opposite signs) -> bilateral reduceOnly close + opposite-side open.
    if abs(cur_qty) > _PLAN_QTY_EPS and (cur_qty * target_sign < 0.0):
        close_signed = -cur_qty
        close_qty = abs(cur_qty)
        close_side = "BUY" if close_signed > 0.0 else "SELL"
        legs: list[PlannedOrderLeg] = [
            PlannedOrderLeg(
                symbol=clean_sym,
                side=close_side,
                quantity=close_qty,
                signed_quantity=close_signed,
                reduce_only=True,
                leg_tag="close",
                reference_price=reference_price,
                estimated_notional=close_qty * reference_price,
                reason=sym_reason,
            )
        ]
        skipped_step = False
        skipped_min_notional = False
        open_qty = quantize_step_size(abs(raw_target_qty), spec.step_size)
        if open_qty <= 0.0 or open_qty < spec.min_qty - _PLAN_QTY_EPS:
            skipped_step = True
        elif open_qty * reference_price < spec.min_notional - 1e-9:
            skipped_min_notional = True
        else:
            open_signed = target_sign * open_qty
            open_side: OrderSide = "BUY" if open_signed > 0.0 else "SELL"
            legs.append(
                PlannedOrderLeg(
                    symbol=clean_sym,
                    side=open_side,
                    quantity=open_qty,
                    signed_quantity=open_signed,
                    reduce_only=False,
                    leg_tag="open",
                    reference_price=reference_price,
                    estimated_notional=open_qty * reference_price,
                    reason=sym_reason,
                )
            )
        return SymbolLegPlan(
            legs=tuple(legs),
            skipped_step_size=skipped_step,
            skipped_min_notional=skipped_min_notional,
        )

    # Case 3: Opening from flat, increasing, or partially reducing a same-side position.
    quantized_abs_target = quantize_step_size(abs(raw_target_qty), spec.step_size)
    if quantized_abs_target <= 0.0 or quantized_abs_target < spec.min_qty - _PLAN_QTY_EPS:
        if abs(cur_qty) <= _PLAN_QTY_EPS:
            return SymbolLegPlan(legs=(), skipped_step_size=True)
        quantized_target = 0.0
    else:
        quantized_target = target_sign * quantized_abs_target

    delta_signed = quantized_target - cur_qty
    if abs(delta_signed) <= _PLAN_QTY_EPS:
        return SymbolLegPlan(legs=())

    is_reducing = abs(cur_qty) > _PLAN_QTY_EPS and (cur_qty * delta_signed < 0.0)
    if is_reducing and abs(abs(delta_signed) - abs(cur_qty)) <= _PLAN_QTY_EPS:
        order_qty = abs(cur_qty)
    else:
        order_qty = quantize_step_size(abs(delta_signed), spec.step_size)

    if order_qty <= 0.0 or (not is_reducing and order_qty < spec.min_qty - _PLAN_QTY_EPS):
        return SymbolLegPlan(legs=(), skipped_step_size=True)

    est_notional = order_qty * reference_price
    if not is_reducing and est_notional < spec.min_notional - 1e-9:
        return SymbolLegPlan(legs=(), skipped_min_notional=True)

    signed_order = order_qty if delta_signed > 0.0 else -order_qty
    order_side: OrderSide = "BUY" if signed_order > 0.0 else "SELL"
    leg_tag: OrderLegTag = "red" if is_reducing else "open"
    return SymbolLegPlan(
        legs=(
            PlannedOrderLeg(
                symbol=clean_sym,
                side=order_side,
                quantity=order_qty,
                signed_quantity=signed_order,
                reduce_only=is_reducing,
                leg_tag=leg_tag,
                reference_price=reference_price,
                estimated_notional=est_notional,
                reason=sym_reason,
            ),
        )
    )


def quantize_step_size(quantity: float, step_size: float) -> float:
    """Floor a non-negative order quantity to an exact exchange `stepSize` increment."""
    if not math.isfinite(quantity) or quantity <= 0.0:
        return 0.0
    if not math.isfinite(step_size) or step_size <= 0.0:
        return float(quantity)
    d_qty = Decimal(str(quantity))
    d_step = Decimal(str(step_size))
    # Tiny tolerance prevents binary float noise (e.g. 0.3 / 0.1 = 2.9999999999999996)
    # from truncating an exact exchange step multiple.
    steps = (d_qty / d_step + Decimal("1e-12")).to_integral_value(rounding=ROUND_FLOOR)
    if steps <= 0:
        return 0.0
    return float(steps * d_step)


def compute_maintenance_margin(
    abs_notional: float,
    brackets: Sequence[MarginBracket] | None = None,
    *,
    fallback_maint_margin_percent: float = 2.5,
) -> float:
    """Compute Binance USD-M tiered maintenance margin: `abs_notional * mmr - cum`."""
    if not math.isfinite(abs_notional) or abs_notional <= 0.0:
        return 0.0
    if brackets:
        ordered = sorted(brackets, key=lambda b: (b.notional_floor, b.bracket))
        selected = ordered[-1]
        for tier in ordered:
            if tier.notional_floor <= abs_notional < tier.notional_cap:
                selected = tier
                break
        mm = abs_notional * selected.maint_margin_ratio - selected.cum
        return max(0.0, float(mm))
    ratio = fallback_maint_margin_percent / 100.0 if fallback_maint_margin_percent > 0.0 else 0.025
    return max(0.0, float(abs_notional * ratio))


def compute_dynamic_slippage_frac(
    order_notional: float,
    *,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    bar_quote_volume: float,
    cost_model: CostModelConfig,
) -> float:
    """Compute fractional adverse slippage scaled by bar range volatility and liquidity."""
    if not math.isfinite(order_notional) or order_notional <= 0.0:
        return 0.0
    if cost_model.cost_multiplier == 0.0:
        return 0.0

    base_frac = cost_model.base_slippage_bps * 1e-4

    if (
        math.isfinite(bar_high)
        and math.isfinite(bar_low)
        and math.isfinite(bar_close)
        and bar_close > 0.0
    ):
        bar_range_vol = max(0.0, (bar_high - bar_low) / bar_close)
    else:
        bar_range_vol = 0.0
    vol_frac = cost_model.volatility_slippage_coeff * bar_range_vol

    if math.isfinite(bar_quote_volume) and bar_quote_volume > 0.0:
        effective_qvol = max(bar_quote_volume, cost_model.min_quote_volume_usdt)
        liq_frac = cost_model.liquidity_slippage_coeff * math.sqrt(order_notional / effective_qvol)
    else:
        liq_frac = cost_model.fallback_slippage_bps * 1e-4

    raw_frac = (base_frac + vol_frac + liq_frac) * cost_model.cost_multiplier
    return float(min(max(0.0, raw_frac), cost_model.max_slippage_frac))


@runtime_checkable
class Broker(Protocol):
    """Unified pure-CPU domain boundary across historical replay, Dry-Run Mode, and Live Mode."""

    def get_account_snapshot(self) -> AccountSnapshot:
        """Return the current cross-margin USDT account state and PnL/cost totals."""
        ...

    def get_positions(self) -> Mapping[str, PositionSnapshot]:
        """Return all currently open perpetual contract positions keyed by contract name."""
        ...

    def get_contract_specs(self) -> Mapping[str, ContractSpec]:
        """Return exchange trading rules and lifecycle metadata keyed by contract name."""
        ...

    def execute_target_exposures(
        self,
        decision_bar_ms: int,
        target_exposures: Mapping[str, float],
        *,
        force_flatten_symbols: Collection[str] = (),
        reason: FillReason = "rebalance",
    ) -> RebalanceResult:
        """Translate target equity-fraction exposures into fills and update account state."""
        ...

    def settle_funding(
        self,
        decision_bar_ms: int,
        settlements: Sequence[FundingSettlementInput],
    ) -> tuple[FundingEvent, ...]:
        """Apply scheduled Funding Settlement cash flows at mark price to open positions."""
        ...

    def reconcile(self) -> ReconciliationReport:
        """Verify internal account and position ledger conservation/reconciliation."""
        ...
