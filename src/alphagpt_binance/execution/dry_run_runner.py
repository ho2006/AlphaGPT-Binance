"""Pure-CPU online Dry-Run Mode execution runner sharing exact BacktestBroker logic."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from alphagpt_binance.data.models import HOUR_MS, DataEndpoints
from alphagpt_binance.execution.backtest_runner import _build_macro_reference_series
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    CostModelConfig,
    ExecutionError,
    FillRecord,
    ReconciliationReport,
)
from alphagpt_binance.execution.dry_run_broker import DryRunBroker, DryRunBrokerConfig
from alphagpt_binance.execution.feed import (
    _REQUIRED_EXECUTION_FIELDS,
    DecisionBarSnapshot,
    PublicMainnetFeed,
    PublicMainnetFeedConfig,
)
from alphagpt_binance.execution.ledger import RuntimeStatusSnapshot, SQLiteAuditLedger
from alphagpt_binance.factors.ast import FactorNode, FieldNode, OpNode
from alphagpt_binance.factors.cpu import evaluate_factor_catalog
from alphagpt_binance.portfolio.config import FactorPortfolioConfig
from alphagpt_binance.portfolio.construction import (
    BarAttribution,
    FactorPortfolioEngine,
    compute_causal_macro_offset,
    compute_lagged_annual_volatility,
)
from alphagpt_binance.runtime.clock import Clock
from alphagpt_binance.runtime.http import HttpTransport
from alphagpt_binance.runtime.stream import MarketStream


def _collect_required_fields(portfolio_config: FactorPortfolioConfig) -> tuple[str, ...]:
    fields: set[str] = set(_REQUIRED_EXECUTION_FIELDS)

    def _walk(node: FactorNode) -> None:
        if isinstance(node, FieldNode):
            fields.add(node.name)
        elif isinstance(node, OpNode):
            for child in node.args:
                _walk(child)

    for fw in portfolio_config.factors:
        _walk(fw.factor.expr)
    return tuple(sorted(fields))


@dataclass(frozen=True, slots=True)
class DryRunConfig:
    """Configuration for executing a Factor Portfolio in Mainnet-feed Dry-Run Mode."""

    ledger_path: Path
    initial_equity: float = 10_000.0
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    use_bbo_fills: bool = True
    symbols: tuple[str, ...] | None = None
    store_dir: Path | None = None
    endpoints: DataEndpoints = field(default_factory=DataEndpoints)
    warmup_bars: int = 168
    poll_interval_seconds: float = 5.0
    max_bars: int | None = None
    once: bool = False


@dataclass(frozen=True, slots=True)
class DryRunBarReport:
    """Per-Decision-Bar execution outcome emitted by DryRunSession."""

    decision_bar_ms: int
    skipped_idempotent: bool
    rebalanced: bool
    fill_count: int
    funding_event_count: int
    account_after: AccountSnapshot
    reconciliation: ReconciliationReport


@dataclass(frozen=True, slots=True)
class DryRunSessionResult:
    """Summary of a completed or bounded Dry-Run Mode execution session."""

    mode: Literal["dry-run"]
    portfolio_name: str
    ledger_path: str
    processed_bars: int
    skipped_duplicate_bars: int
    rebalance_count: int
    total_fills_this_run: int
    total_funding_events_this_run: int
    status: RuntimeStatusSnapshot
    reconciliation: ReconciliationReport
    bar_reports: tuple[DryRunBarReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "portfolio_name": self.portfolio_name,
            "ledger_path": self.ledger_path,
            "processed_bars": self.processed_bars,
            "skipped_duplicate_bars": self.skipped_duplicate_bars,
            "rebalance_count": self.rebalance_count,
            "total_fills_this_run": self.total_fills_this_run,
            "total_funding_events_this_run": self.total_funding_events_this_run,
            "reconciliation": {
                "decision_bar_ms": self.reconciliation.decision_bar_ms,
                "in_sync": self.reconciliation.in_sync,
                "equity_discrepancy": self.reconciliation.equity_discrepancy,
                "position_discrepancies": dict(self.reconciliation.position_discrepancies),
                "notes": list(self.reconciliation.notes),
            },
            "status": self.status.to_dict(),
        }

    def format_text_report(self) -> str:
        header = (
            f"Dry-Run Mode finished | Factor Portfolio={self.portfolio_name} | "
            f"processed_bars={self.processed_bars} | "
            f"skipped_duplicates={self.skipped_duplicate_bars} | "
            f"rebalances={self.rebalance_count} | "
            f"fills={self.total_fills_this_run} | "
            f"funding_events={self.total_funding_events_this_run} | "
            f"reconcile={'in_sync' if self.reconciliation.in_sync else 'MISMATCH'}\n"
        )
        return header + self.status.format_text_report()


class DryRunSession:
    """Stateful, idempotent Dry-Run Mode engine backed by DryRunBroker and SQLiteAuditLedger."""

    def __init__(
        self,
        *,
        portfolio_config: FactorPortfolioConfig,
        broker: DryRunBroker,
        ledger: SQLiteAuditLedger,
        clock: Clock,
        initial_equity: float,
    ) -> None:
        self._portfolio_config = portfolio_config
        self._broker = broker
        self._ledger = ledger
        self._clock = clock
        self._engine = FactorPortfolioEngine(portfolio_config)

        state = self._ledger.initialize_or_load(
            mode="dry-run",
            portfolio_config=portfolio_config,
            initial_equity=initial_equity,
            now_ms=self._clock.now_ms(),
        )
        self._last_decision_bar_ms: int = state.last_decision_bar_ms
        self._prev_equity: float = state.prev_equity
        self._lagged_returns: list[float] = list(state.lagged_returns)
        self._last_vol_scale: float = state.last_vol_scale
        self._last_dd_scale: float = state.last_dd_scale
        self._has_processed_bar: bool = state.last_decision_bar_ms > 0

        if state.last_decision_bar_ms > 0:
            self._broker.restore_state(
                decision_bar_ms=state.last_decision_bar_ms,
                wallet_balance=state.wallet_balance,
                peak_equity=state.peak_equity,
                positions=self._ledger.load_positions(),
                liquidated=state.liquidated,
                liquidation_count=state.liquidation_count,
                liquidation_clearance=state.liquidation_clearance,
                cumulative_fees=state.cumulative_fees,
                cumulative_slippage_cost=state.cumulative_slippage_cost,
                cumulative_funding_pnl=state.cumulative_funding_pnl,
                cumulative_realized_pnl=state.cumulative_realized_pnl,
                fills=self._ledger.load_fills(),
                funding_events=self._ledger.load_funding_events(),
                settled_funding_keys=self._ledger.load_settled_funding_keys(),
            )
            if state.engine_state:
                self._engine.restore_state(state.engine_state)
            if state.kill_switch_active:
                self._engine.latch_kill_switch()

    @property
    def broker(self) -> DryRunBroker:
        return self._broker

    @property
    def engine(self) -> FactorPortfolioEngine:
        return self._engine

    @property
    def last_decision_bar_ms(self) -> int:
        return self._last_decision_bar_ms

    def process_decision_bar(self, snapshot: DecisionBarSnapshot) -> DryRunBarReport:
        """Process one closed Decision Bar causally and commit atomically to SQLite."""
        bar_ms = snapshot.decision_bar_ms
        if bar_ms <= self._last_decision_bar_ms:
            return DryRunBarReport(
                decision_bar_ms=bar_ms,
                skipped_idempotent=True,
                rebalanced=False,
                fill_count=0,
                funding_event_count=0,
                account_after=self._broker.get_account_snapshot(),
                reconciliation=self._broker.reconcile(),
            )

        panel = snapshot.panel
        risk = self._portfolio_config.risk_envelope
        cadence = self._portfolio_config.rebalance_cadence_hours
        t_idx = panel.decision_bars_ms.size - 1
        if int(panel.decision_bars_ms[t_idx]) != bar_ms:
            raise ExecutionError(
                f"FactorPanel tail bar {int(panel.decision_bars_ms[t_idx])} != snapshot {bar_ms}"
            )

        # 1. Advance market states + live BBO and settle scheduled Funding Settlements.
        self._broker.advance_bar(
            bar_ms,
            snapshot.market_states,
            book_tickers=snapshot.book_tickers if snapshot.book_tickers else None,
        )
        settled_funding = self._broker.settle_funding(bar_ms, snapshot.funding_settlements)
        bar_funding_pnl = sum(ev.cash_flow for ev in settled_funding)

        # 2. Record lagged hourly return (identical to BacktestBroker runner).
        snap_pre = self._broker.get_account_snapshot()
        if self._has_processed_bar:
            if self._prev_equity > 0.0 and not snap_pre.liquidated:
                self._lagged_returns.append((snap_pre.equity / self._prev_equity) - 1.0)
            else:
                self._lagged_returns.append(0.0)

        # 3. Evaluate causal Factors over the panel and slice the current Decision Bar.
        factor_outputs = evaluate_factor_catalog(self._portfolio_config.factor_specs, panel)
        bar_factor_slices: Mapping[str, npt.NDArray[np.float64]] = {
            fname: mat[t_idx] for fname, mat in factor_outputs.items()
        }

        positions = self._broker.get_positions()
        force_syms = snapshot.force_flatten_symbols
        exited_held = any(
            (sym in force_syms)
            or (
                sym in panel.symbols
                and not bool(panel.universe_mask[t_idx, panel.symbols.index(sym)])
            )
            for sym in positions
        )
        urgent_dd_half = (
            snap_pre.drawdown >= risk.drawdown_half_threshold and self._last_dd_scale > 0.5
        )
        urgent_kill = (
            snap_pre.drawdown >= risk.drawdown_kill_threshold or self._engine.kill_switch_triggered
        )
        is_cadence_bar = ((bar_ms // HOUR_MS) % cadence) == 0

        cur_exposures: dict[str, float] = {
            sym: (
                (positions[sym].notional / snap_pre.equity)
                if (sym in positions and snap_pre.equity > 0.0)
                else 0.0
            )
            for sym in panel.symbols
        }

        bar_fees = 0.0
        bar_slippage = 0.0
        bar_turnover = 0.0
        fills_this_bar: tuple[FillRecord, ...] = ()
        rebalanced = False
        attribution: BarAttribution

        if not snap_pre.liquidated and (
            is_cadence_bar or exited_held or urgent_dd_half or urgent_kill
        ):
            lagged_vol = compute_lagged_annual_volatility(
                self._lagged_returns,
                lookback_bars=risk.vol_lookback_bars,
                min_observations=risk.vol_min_observations,
                annualization_hours=risk.annualization_hours,
            )
            macro_ref_series = _build_macro_reference_series(
                symbols=panel.symbols,
                close_matrix=panel.get_field("close"),
                universe_mask=panel.universe_mask,
                reference_symbol=risk.macro_offset.reference_symbol,
            )
            macro_sig = compute_causal_macro_offset(macro_ref_series, risk.macro_offset)

            decision = self._engine.decide_bar(
                decision_bar_ms=bar_ms,
                symbols=panel.symbols,
                universe_mask=panel.universe_mask[t_idx],
                factor_values=bar_factor_slices,
                current_exposures=cur_exposures,
                drawdown=snap_pre.drawdown,
                force_flatten_symbols=force_syms,
                lagged_annual_volatility=lagged_vol,
                macro_offset_signal=macro_sig,
            )
            self._last_vol_scale = decision.vol_scale
            self._last_dd_scale = decision.drawdown_scale

            exec_targets = {
                sym: exp
                for sym, exp in decision.target_exposures.items()
                if sym in snapshot.market_states
            }
            exec_force = tuple(
                sym for sym in decision.force_flattened_symbols if sym in snapshot.market_states
            )
            self._ledger.begin_rebalance(
                decision_bar_ms=bar_ms,
                target_exposures=exec_targets,
                now_ms=self._clock.now_ms(),
            )
            rebal_res = self._broker.execute_target_exposures(
                bar_ms,
                exec_targets,
                force_flatten_symbols=exec_force,
                reason="kill_switch" if decision.kill_switch_triggered else "rebalance",
            )
            rebalanced = True
            fills_this_bar = rebal_res.fills
            bar_fees = sum(f.fee for f in fills_this_bar)
            bar_slippage = sum(f.slippage_cost for f in fills_this_bar)
            if snap_pre.equity > 0.0:
                bar_turnover = sum(f.notional for f in fills_this_bar) / snap_pre.equity
            attribution = decision.attribution
        else:
            attribution = self._engine.attribute_held_bar(
                decision_bar_ms=bar_ms,
                symbols=panel.symbols,
                universe_mask=panel.universe_mask[t_idx],
                factor_values=bar_factor_slices,
                current_exposures=cur_exposures,
            )

        snap_post = self._broker.get_account_snapshot()
        self._prev_equity = snap_post.equity
        self._last_decision_bar_ms = bar_ms
        self._has_processed_bar = True

        # Keep lagged_returns bounded to what volatility targeting needs + margin.
        max_ret_window = max(risk.vol_lookback_bars * 2, 512)
        if len(self._lagged_returns) > max_ret_window:
            self._lagged_returns = self._lagged_returns[-max_ret_window:]

        self._ledger.commit_decision_bar(
            decision_bar_ms=bar_ms,
            account=snap_post,
            positions=self._broker.get_positions(),
            fills=fills_this_bar,
            funding_events=settled_funding,
            attribution=attribution,
            rebalanced=rebalanced,
            bar_fees=bar_fees,
            bar_slippage_cost=bar_slippage,
            bar_funding_pnl=bar_funding_pnl,
            bar_turnover=bar_turnover,
            vol_scale=self._last_vol_scale,
            drawdown_scale=self._last_dd_scale,
            liquidation_clearance=self._broker.liquidation_clearance,
            prev_equity=self._prev_equity,
            lagged_returns=self._lagged_returns,
            engine_state=self._engine.export_state(),
            now_ms=self._clock.now_ms(),
        )

        return DryRunBarReport(
            decision_bar_ms=bar_ms,
            skipped_idempotent=False,
            rebalanced=rebalanced,
            fill_count=len(fills_this_bar),
            funding_event_count=len(settled_funding),
            account_after=snap_post,
            reconciliation=self._broker.reconcile(),
        )


def run_dry_run(
    portfolio_config: FactorPortfolioConfig,
    config: DryRunConfig,
    *,
    http: HttpTransport,
    clock: Clock,
    market_stream: MarketStream | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_bar: Callable[[DryRunBarReport], None] | None = None,
) -> DryRunSessionResult:
    """Execute a locked Factor Portfolio in pure-CPU Mainnet-feed Dry-Run Mode."""
    required_fields = _collect_required_fields(portfolio_config)
    feed = PublicMainnetFeed(
        http=http,
        clock=clock,
        config=PublicMainnetFeedConfig(
            endpoints=config.endpoints,
            symbols=config.symbols,
            store_dir=config.store_dir,
            warmup_bars=config.warmup_bars,
            required_fields=required_fields,
            poll_interval_seconds=config.poll_interval_seconds,
            once=config.once,
        ),
        market_stream=market_stream,
    )

    with SQLiteAuditLedger(config.ledger_path) as ledger:
        existing_state = ledger.load_state()
        resume_bar_ms = existing_state.last_decision_bar_ms if existing_state is not None else 0
        feed.bootstrap(resume_from_bar_ms=resume_bar_ms)

        broker = DryRunBroker(
            specs=feed.contract_specs,
            brackets=feed.margin_brackets,
            config=DryRunBrokerConfig(
                initial_equity=config.initial_equity,
                cost_model=config.cost_model,
                use_bbo_fills=config.use_bbo_fills,
            ),
        )
        session = DryRunSession(
            portfolio_config=portfolio_config,
            broker=broker,
            ledger=ledger,
            clock=clock,
            initial_equity=config.initial_equity,
        )

        reports: list[DryRunBarReport] = []
        processed = 0
        skipped = 0
        rebalance_count = 0
        total_fills = 0
        total_funding = 0

        try:
            while True:
                if stop_requested is not None and stop_requested():
                    break
                if config.max_bars is not None and processed >= config.max_bars:
                    break
                snapshot = feed.next_decision_bar()
                if snapshot is None:
                    break
                bar_report = session.process_decision_bar(snapshot)
                reports.append(bar_report)
                if bar_report.skipped_idempotent:
                    skipped += 1
                else:
                    processed += 1
                    if bar_report.rebalanced:
                        rebalance_count += 1
                    total_fills += bar_report.fill_count
                    total_funding += bar_report.funding_event_count
                if on_bar is not None:
                    on_bar(bar_report)
                if config.once and market_stream is None:
                    break
        finally:
            feed.close()
            ledger.checkpoint()

        status = ledger.build_status_snapshot()
        reconciliation = broker.reconcile()

    return DryRunSessionResult(
        mode="dry-run",
        portfolio_name=portfolio_config.name,
        ledger_path=str(config.ledger_path),
        processed_bars=processed,
        skipped_duplicate_bars=skipped,
        rebalance_count=rebalance_count,
        total_fills_this_run=total_fills,
        total_funding_events_this_run=total_funding,
        status=status,
        reconciliation=reconciliation,
        bar_reports=tuple(reports),
    )
