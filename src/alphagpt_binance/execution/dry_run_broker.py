"""Pure-CPU DryRunBroker implementing the unified Broker protocol with live BBO fills."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from alphagpt_binance.data.models import ContractSpec, MarginBracket
from alphagpt_binance.execution.backtest_broker import (
    BacktestBroker,
    BacktestBrokerConfig,
    _MutablePosition,
)
from alphagpt_binance.execution.broker import (
    BarMarketState,
    CostModelConfig,
    FillRecord,
    FundingEvent,
    LiquidationEvent,
    PositionSnapshot,
    compute_dynamic_slippage_frac,
)
from alphagpt_binance.runtime.stream import BookTickerEvent


@dataclass(frozen=True, slots=True)
class DryRunBrokerConfig:
    """Configuration for cross-margin USDT Dry-Run Mode simulated Broker."""

    initial_equity: float = 10_000.0
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    use_bbo_fills: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_equity) or self.initial_equity <= 0.0:
            raise ValueError(f"initial_equity must be finite and > 0, got {self.initial_equity!r}")


class DryRunBroker(BacktestBroker):
    """Unified Broker for Mainnet-feed Dry-Run Mode with exact BacktestBroker accounting parity.

    Shares identical cross-margin USDT compounding, tiered maintenance margin, absorbing
    liquidation, Funding Settlement deduplication, exchange stepSize/minNotional filters,
    and conservation reconciliation with `BacktestBroker`. When live BBO quotes are supplied,
    BUY fills cross the live ask and SELL fills cross the live bid before applying any
    configured adverse slippage.
    """

    def __init__(
        self,
        *,
        specs: Mapping[str, ContractSpec],
        brackets: Mapping[str, Sequence[MarginBracket]] | None = None,
        config: DryRunBrokerConfig | None = None,
    ) -> None:
        resolved = config if config is not None else DryRunBrokerConfig()
        self._dry_run_config = resolved
        self._book_tickers: dict[str, BookTickerEvent] = {}
        super().__init__(
            specs=specs,
            brackets=brackets,
            config=BacktestBrokerConfig(
                initial_equity=resolved.initial_equity,
                cost_model=resolved.cost_model,
            ),
        )

    @property
    def dry_run_config(self) -> DryRunBrokerConfig:
        return self._dry_run_config

    @property
    def book_tickers(self) -> Mapping[str, BookTickerEvent]:
        return MappingProxyType(self._book_tickers)

    @property
    def liquidation_clearance(self) -> float:
        return self._liquidation_clearance

    @property
    def settled_funding_keys(self) -> frozenset[tuple[str, int]]:
        return frozenset(self._settled_funding_keys)

    def update_contract_metadata(
        self,
        *,
        specs: Mapping[str, ContractSpec] | None = None,
        brackets: Mapping[str, Sequence[MarginBracket]] | None = None,
    ) -> None:
        """Refresh public exchange ContractSpec and MarginBracket tables in-place."""
        if specs is not None:
            for sym, spec in specs.items():
                self._specs[sym.strip().upper()] = spec
        if brackets is not None:
            for sym, tiers in brackets.items():
                if tiers:
                    self._brackets[sym.strip().upper()] = tuple(
                        sorted(tiers, key=lambda b: (b.notional_floor, b.bracket))
                    )

    def update_book_tickers(self, book_tickers: Mapping[str, BookTickerEvent]) -> None:
        """Record the latest public best bid/offer (BBO) quotes per contract."""
        for sym, ticker in book_tickers.items():
            self._book_tickers[sym.strip().upper()] = ticker

    def clear_book_tickers(self) -> None:
        """Clear cached BBO quotes (falling back to BarMarketState.close)."""
        self._book_tickers.clear()

    def advance_bar(
        self,
        decision_bar_ms: int,
        market_states: Mapping[str, BarMarketState],
        *,
        book_tickers: Mapping[str, BookTickerEvent] | None = None,
    ) -> LiquidationEvent | None:
        """Advance market data and optional live BBO quotes to `decision_bar_ms`."""
        if book_tickers is not None:
            self.update_book_tickers(book_tickers)
        return super().advance_bar(decision_bar_ms, market_states)

    def _execution_price(
        self,
        state: BarMarketState,
        order_notional: float,
        *,
        is_buy: bool,
        symbol: str = "",
    ) -> float:
        base_price = state.close
        if self._dry_run_config.use_bbo_fills and symbol:
            ticker = self._book_tickers.get(symbol)
            if ticker is not None:
                base_price = ticker.ask_price if is_buy else ticker.bid_price

        slip_frac = compute_dynamic_slippage_frac(
            order_notional,
            bar_high=state.high,
            bar_low=state.low,
            bar_close=state.close,
            bar_quote_volume=state.quote_volume,
            cost_model=self._config.cost_model,
        )
        return base_price * (1.0 + slip_frac) if is_buy else base_price * (1.0 - slip_frac)

    def restore_state(
        self,
        *,
        decision_bar_ms: int,
        wallet_balance: float,
        peak_equity: float,
        positions: Mapping[str, PositionSnapshot],
        liquidated: bool,
        liquidation_count: int,
        liquidation_clearance: float,
        cumulative_fees: float,
        cumulative_slippage_cost: float,
        cumulative_funding_pnl: float,
        cumulative_realized_pnl: float,
        fills: Sequence[FillRecord] = (),
        funding_events: Sequence[FundingEvent] = (),
        settled_funding_keys: Collection[tuple[str, int]] = (),
    ) -> None:
        """Restore persisted SQLite ledger state for seamless process restart continuity."""
        self._decision_bar_ms = int(decision_bar_ms)
        self._wallet_balance = float(wallet_balance)
        self._peak_equity = float(peak_equity)
        self._liquidated = bool(liquidated)
        self._liquidation_count = int(liquidation_count)
        self._liquidation_clearance = float(liquidation_clearance)
        self._cumulative_fees = float(cumulative_fees)
        self._cumulative_slippage_cost = float(cumulative_slippage_cost)
        self._cumulative_funding_pnl = float(cumulative_funding_pnl)
        self._cumulative_realized_pnl = float(cumulative_realized_pnl)

        self._positions = {
            sym.strip().upper(): _MutablePosition(
                symbol=sym.strip().upper(),
                quantity=float(pos.quantity),
                entry_price=float(pos.entry_price),
            )
            for sym, pos in positions.items()
            if abs(float(pos.quantity)) > 1e-12
        }
        # Seed last known market states from persisted mark prices so emergency Kill-Switch
        # force_flatten or account inspection works immediately after restart before a new bar.
        for sym, pos in positions.items():
            clean_sym = sym.strip().upper()
            if clean_sym in self._positions and clean_sym not in self._market_states:
                px = float(pos.mark_price) if pos.mark_price > 0.0 else float(pos.entry_price)
                if math.isfinite(px) and px > 0.0:
                    self._market_states[clean_sym] = BarMarketState(
                        decision_bar_ms=int(decision_bar_ms),
                        open_time_ms=max(0, int(decision_bar_ms) - 3_600_000),
                        close=px,
                        high=px,
                        low=px,
                        quote_volume=0.0,
                        mark_close=px,
                        mark_high=px,
                        mark_low=px,
                    )
        self._fills = list(fills)
        self._funding_events = list(funding_events)
        self._settled_funding_keys = {
            (sym.strip().upper(), int(ts)) for sym, ts in settled_funding_keys
        }
        for ev in self._funding_events:
            self._settled_funding_keys.add((ev.symbol, ev.funding_time_ms))
