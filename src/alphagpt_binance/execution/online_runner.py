"""Shared pure-CPU online Decision Bar orchestration across Dry-Run, Canary, and Live Modes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from alphagpt_binance.data.models import HOUR_MS
from alphagpt_binance.execution.backtest_runner import _build_macro_reference_series
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    Broker,
    ExecutionError,
    FillReason,
    FillRecord,
    FundingEvent,
    RebalanceResult,
    ReconciliationReport,
)
from alphagpt_binance.execution.feed import (
    _REQUIRED_EXECUTION_FIELDS,
    DecisionBarSnapshot,
    PublicMainnetFeed,
)
from alphagpt_binance.execution.kill_switch import KillSwitchConfig, KillSwitchGuard
from alphagpt_binance.execution.ledger import (
    DecisionBarCommit,
    RebalanceJournalEntry,
    RuntimeLedgerState,
    RuntimeMode,
    RuntimeStatusSnapshot,
    SQLiteAuditLedger,
)
from alphagpt_binance.execution.lifecycle import GracefulShutdownController
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookNotifier,
)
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


def collect_required_fields(portfolio_config: FactorPortfolioConfig) -> tuple[str, ...]:
    """Collect all canonical market fields required to evaluate a Factor Portfolio online."""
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
class OnlineBarReport:
    """Unified per-Decision-Bar execution outcome across Dry-Run, Canary, and Live Modes."""

    decision_bar_ms: int
    skipped_idempotent: bool
    rebalanced: bool
    fill_count: int
    funding_event_count: int
    slippage_skip_count: int
    recovered_from_crash: bool
    account_after: AccountSnapshot
    reconciliation: ReconciliationReport
    kill_switch_triggered: bool = False
    kill_switch_reason: str | None = None


@dataclass(frozen=True, slots=True)
class OnlineBrokerHooks:
    """Mode-specific Broker integration callbacks parameterized over the unified Broker seam."""

    sync_before_bar: Callable[
        [DecisionBarSnapshot], tuple[AccountSnapshot, tuple[FundingEvent, ...]]
    ]
    execute_rebalance: Callable[
        [int, Mapping[str, float], Sequence[str], FillReason, bool],
        RebalanceResult,
    ]
    order_failure_exceptions: tuple[type[Exception], ...] = (Exception,)
    get_liquidation_clearance: Callable[[], float] = lambda: 0.0
    get_slippage_skip_count: Callable[[], int] = lambda: 0
    reconcile_superseded_in_progress: Callable[[RebalanceJournalEntry], None] | None = None
    restore_broker_state: (
        Callable[[RuntimeLedgerState, RebalanceJournalEntry | None], None] | None
    ) = None


@dataclass(frozen=True, slots=True)
class OnlineLoopSummary:
    """Aggregated outcome of a completed online trading loop."""

    processed_bars: int
    skipped_duplicate_bars: int
    rebalance_count: int
    total_fills_this_run: int
    total_funding_events_this_run: int
    total_slippage_skips_this_run: int
    status: RuntimeStatusSnapshot
    reconciliation: ReconciliationReport
    bar_reports: tuple[OnlineBarReport, ...]


class OnlineSession:
    """Unified stateful online Decision Bar session shared across Dry-Run, Canary, and Live."""

    def __init__(
        self,
        *,
        mode: RuntimeMode,
        portfolio_config: FactorPortfolioConfig,
        broker: Broker,
        hooks: OnlineBrokerHooks,
        ledger: SQLiteAuditLedger,
        clock: Clock,
        initial_equity: float,
        kill_switch_config: KillSwitchConfig | None = None,
        logger: StructuredJsonLogger | None = None,
        notifier: WebhookNotifier | None = None,
        enforce_startup_latch: bool = True,
    ) -> None:
        self._mode: RuntimeMode = mode
        self._portfolio_config = portfolio_config
        self._broker = broker
        self._hooks = hooks
        self._ledger = ledger
        self._clock = clock
        self._logger = logger
        self._notifier = notifier
        self._engine = FactorPortfolioEngine(portfolio_config)

        state = self._ledger.initialize_or_load(
            mode=mode,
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
        self._in_progress_rebalance: RebalanceJournalEntry | None = (
            self._ledger.load_in_progress_rebalance()
        )

        if self._hooks.restore_broker_state is not None:
            self._hooks.restore_broker_state(state, self._in_progress_rebalance)
        if state.engine_state:
            self._engine.restore_state(state.engine_state)
        if state.kill_switch_active:
            self._engine.latch_kill_switch()

        self._kill_switch = KillSwitchGuard(
            ledger=self._ledger,
            clock=self._clock,
            mode=mode,
            portfolio_name=portfolio_config.name,
            config=kill_switch_config,
            default_drawdown_kill_threshold=portfolio_config.risk_envelope.drawdown_kill_threshold,
            logger=self._logger,
            notifier=self._notifier,
        )
        if enforce_startup_latch:
            self._kill_switch.enforce_startup_latch()

    @property
    def mode(self) -> RuntimeMode:
        return self._mode

    @property
    def broker(self) -> Broker:
        return self._broker

    @property
    def engine(self) -> FactorPortfolioEngine:
        return self._engine

    @property
    def kill_switch(self) -> KillSwitchGuard:
        return self._kill_switch

    @property
    def last_decision_bar_ms(self) -> int:
        return self._last_decision_bar_ms

    def _finalize_kill_switch_bar(
        self,
        *,
        bar_ms: int,
        ks_reason: str,
        flattened: bool,
        flatten_fills: tuple[FillRecord, ...],
        funding_events: tuple[FundingEvent, ...],
        bar_funding_pnl: float,
        attribution: BarAttribution | None,
        recovered_from_crash: bool,
        prior_fills: tuple[FillRecord, ...] = (),
        prior_fill_order_ids: tuple[tuple[str | None, str | None], ...] = (),
        prior_rebalanced: bool = False,
        prior_bar_fees: float = 0.0,
        prior_bar_slippage: float = 0.0,
        prior_bar_turnover: float = 0.0,
        recon: ReconciliationReport | None = None,
        advance_bar_cursor: bool = True,
    ) -> OnlineBarReport:
        self._engine.latch_kill_switch()
        snap_post = self._broker.get_account_snapshot()
        self._prev_equity = snap_post.equity
        if advance_bar_cursor and bar_ms > 0:
            self._last_decision_bar_ms = bar_ms
            self._has_processed_bar = True
        self._in_progress_rebalance = None

        total_bar_fees = prior_bar_fees + sum(f.fee for f in flatten_fills)
        total_bar_slippage = prior_bar_slippage + sum(f.slippage_cost for f in flatten_fills)
        if prior_bar_turnover > 0.0:
            total_turnover = prior_bar_turnover
        else:
            total_turnover = (
                sum(f.notional for f in flatten_fills) / snap_post.equity
                if snap_post.equity > 0.0
                else 0.0
            )
        rebal_flag = prior_rebalanced or flattened

        # Flatten fills were already persisted atomically by KillSwitchGuard.trigger().
        if advance_bar_cursor and bar_ms > 0:
            self._ledger.commit_decision_bar(
                DecisionBarCommit(
                    decision_bar_ms=bar_ms,
                    account=snap_post,
                    positions=self._broker.get_positions(),
                    fills=prior_fills,
                    fill_order_ids=prior_fill_order_ids or None,
                    funding_events=funding_events,
                    attribution=attribution,
                    rebalanced=rebal_flag,
                    bar_fees=total_bar_fees,
                    bar_slippage_cost=total_bar_slippage,
                    bar_funding_pnl=bar_funding_pnl,
                    bar_turnover=total_turnover,
                    vol_scale=self._last_vol_scale,
                    drawdown_scale=0.0,
                    liquidation_clearance=self._hooks.get_liquidation_clearance(),
                    prev_equity=self._prev_equity,
                    lagged_returns=self._lagged_returns,
                    engine_state=self._engine.export_state(),
                    now_ms=self._clock.now_ms(),
                    kill_switch_triggered=True,
                    kill_switch_reason=ks_reason,
                )
            )

        return OnlineBarReport(
            decision_bar_ms=bar_ms,
            skipped_idempotent=False,
            rebalanced=rebal_flag,
            fill_count=len(prior_fills) + len(flatten_fills),
            funding_event_count=len(funding_events),
            slippage_skip_count=self._hooks.get_slippage_skip_count(),
            recovered_from_crash=recovered_from_crash,
            account_after=snap_post,
            reconciliation=recon if recon is not None else self._broker.reconcile(),
            kill_switch_triggered=True,
            kill_switch_reason=ks_reason,
        )

    def check_feed_freshness(
        self,
        *,
        event_received_at_ms: int,
        decision_bar_ms: int,
    ) -> OnlineBarReport | None:
        """Evaluate feed staleness on idle/timeout polls and halt via Kill-Switch if stale."""
        stale_event = self._kill_switch.check_market_freshness(
            event_received_at_ms=event_received_at_ms,
            decision_bar_ms=decision_bar_ms,
            broker=self._broker,
        )
        if stale_event is None:
            return None
        return self._finalize_kill_switch_bar(
            bar_ms=decision_bar_ms,
            ks_reason=stale_event.reason,
            flattened=stale_event.flattened,
            flatten_fills=stale_event.flatten_fills,
            funding_events=(),
            bar_funding_pnl=0.0,
            attribution=None,
            recovered_from_crash=False,
            advance_bar_cursor=False,
        )

    def process_decision_bar(self, snapshot: DecisionBarSnapshot) -> OnlineBarReport:
        """Process one closed Decision Bar causally and commit atomically to SQLite."""
        self._kill_switch.enforce_startup_latch()

        bar_ms = snapshot.decision_bar_ms
        in_prog = self._in_progress_rebalance
        recovering_same_bar = in_prog is not None and in_prog.decision_bar_ms == bar_ms
        recovering_superseded_bar = in_prog is not None and in_prog.decision_bar_ms < bar_ms
        recovered_from_crash = recovering_same_bar or recovering_superseded_bar

        if bar_ms <= self._last_decision_bar_ms and not recovering_same_bar:
            return OnlineBarReport(
                decision_bar_ms=bar_ms,
                skipped_idempotent=True,
                rebalanced=False,
                fill_count=0,
                funding_event_count=0,
                slippage_skip_count=0,
                recovered_from_crash=False,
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

        # 0. Guard against stale market data (> stale_feed_threshold_ms) before trading.
        stale_event = self._kill_switch.check_market_freshness(
            event_received_at_ms=snapshot.event_received_at_ms,
            decision_bar_ms=bar_ms,
            broker=self._broker,
        )
        if stale_event is not None:
            return self._finalize_kill_switch_bar(
                bar_ms=bar_ms,
                ks_reason=stale_event.reason,
                flattened=stale_event.flattened,
                flatten_fills=stale_event.flatten_fills,
                funding_events=(),
                bar_funding_pnl=0.0,
                attribution=None,
                recovered_from_crash=recovered_from_crash,
            )

        # 0b. If restarting AFTER T+1h already closed while bar T was in_progress, reconcile all
        #     pre-crash fills from bar T first, then proceed to rebalance cleanly on bar T+1h.
        if recovering_superseded_bar and in_prog is not None:
            if self._hooks.reconcile_superseded_in_progress is not None:
                self._hooks.reconcile_superseded_in_progress(in_prog)
            self._ledger.mark_rebalance_superseded(
                decision_bar_ms=in_prog.decision_bar_ms,
                now_ms=self._clock.now_ms(),
            )
            self._in_progress_rebalance = None

        # 1. Sync broker market/account state and settle scheduled Funding Settlements.
        snap_pre, settled_funding = self._hooks.sync_before_bar(snapshot)
        bar_funding_pnl = sum(ev.cash_flow for ev in settled_funding)

        # 2. Record lagged hourly return (identical to BacktestBroker runner).
        if self._has_processed_bar:
            if self._prev_equity > 0.0 and not snap_pre.liquidated:
                self._lagged_returns.append((snap_pre.equity / self._prev_equity) - 1.0)
            else:
                self._lagged_returns.append(0.0)

        # 2b. Automated hard-drawdown Kill-Switch guard (honors persisted peak_equity).
        dd_ks_event = self._kill_switch.check_drawdown(
            snap_pre,
            decision_bar_ms=bar_ms,
            broker=self._broker,
        )
        if dd_ks_event is not None:
            return self._finalize_kill_switch_bar(
                bar_ms=bar_ms,
                ks_reason=dd_ks_event.reason,
                flattened=dd_ks_event.flattened,
                flatten_fills=dd_ks_event.flatten_fills,
                funding_events=settled_funding,
                bar_funding_pnl=bar_funding_pnl,
                attribution=None,
                recovered_from_crash=recovered_from_crash,
            )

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
        fill_order_ids: tuple[tuple[str | None, str | None], ...] = ()
        rebalanced = False
        attribution: BarAttribution
        prev_dd_scale = self._last_dd_scale
        drawdown_brake_activated = False

        if not snap_pre.liquidated and (
            recovered_from_crash or is_cadence_bar or exited_held or urgent_dd_half or urgent_kill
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
            drawdown_brake_activated = (
                decision.drawdown_scale <= 0.5 < prev_dd_scale
                and not decision.kill_switch_triggered
            )

            exec_force = tuple(
                sym for sym in decision.force_flattened_symbols if sym in snapshot.market_states
            )
            if recovering_same_bar and in_prog is not None:
                exec_targets = {
                    sym: exp
                    for sym, exp in in_prog.target_exposures.items()
                    if sym in snapshot.market_states
                }
            else:
                exec_targets = {
                    sym: exp
                    for sym, exp in decision.target_exposures.items()
                    if sym in snapshot.market_states
                }
                self._ledger.begin_rebalance(
                    decision_bar_ms=bar_ms,
                    target_exposures=exec_targets,
                    now_ms=self._clock.now_ms(),
                )

            try:
                rebal_res = self._hooks.execute_rebalance(
                    bar_ms,
                    exec_targets,
                    exec_force,
                    "kill_switch" if decision.kill_switch_triggered else "rebalance",
                    recovering_same_bar,
                )
            except self._hooks.order_failure_exceptions as exc:
                order_ks = self._kill_switch.record_order_failure(
                    error=str(exc),
                    decision_bar_ms=bar_ms,
                    broker=self._broker,
                )
                if order_ks is not None:
                    return self._finalize_kill_switch_bar(
                        bar_ms=bar_ms,
                        ks_reason=order_ks.reason,
                        flattened=order_ks.flattened,
                        flatten_fills=order_ks.flatten_fills,
                        funding_events=settled_funding,
                        bar_funding_pnl=bar_funding_pnl,
                        attribution=decision.attribution,
                        recovered_from_crash=recovered_from_crash,
                    )
                attribution = self._engine.attribute_held_bar(
                    decision_bar_ms=bar_ms,
                    symbols=panel.symbols,
                    universe_mask=panel.universe_mask[t_idx],
                    factor_values=bar_factor_slices,
                    current_exposures=cur_exposures,
                )
            else:
                self._kill_switch.record_order_success()
                rebalanced = True
                fills_this_bar = rebal_res.fills
                fill_order_ids = rebal_res.fill_order_ids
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

        # 4. Reconcile post-rebalance Broker state; persistent mismatch triggers Kill-Switch.
        recon = self._broker.reconcile()
        recon_ks = self._kill_switch.check_reconciliation(recon, broker=self._broker)
        if recon_ks is not None:
            return self._finalize_kill_switch_bar(
                bar_ms=bar_ms,
                ks_reason=recon_ks.reason,
                flattened=recon_ks.flattened,
                flatten_fills=recon_ks.flatten_fills,
                funding_events=settled_funding,
                bar_funding_pnl=bar_funding_pnl,
                attribution=attribution,
                recovered_from_crash=recovered_from_crash,
                prior_fills=fills_this_bar,
                prior_fill_order_ids=fill_order_ids,
                prior_rebalanced=rebalanced,
                prior_bar_fees=bar_fees,
                prior_bar_slippage=bar_slippage,
                prior_bar_turnover=bar_turnover,
                recon=recon,
            )

        snap_post = self._broker.get_account_snapshot()
        self._prev_equity = snap_post.equity
        self._last_decision_bar_ms = bar_ms
        self._has_processed_bar = True
        self._in_progress_rebalance = None

        max_ret_window = max(risk.vol_lookback_bars * 2, 512)
        if len(self._lagged_returns) > max_ret_window:
            self._lagged_returns = self._lagged_returns[-max_ret_window:]

        self._ledger.commit_decision_bar(
            DecisionBarCommit(
                decision_bar_ms=bar_ms,
                account=snap_post,
                positions=self._broker.get_positions(),
                fills=fills_this_bar,
                fill_order_ids=fill_order_ids or None,
                funding_events=settled_funding,
                attribution=attribution,
                rebalanced=rebalanced,
                bar_fees=bar_fees,
                bar_slippage_cost=bar_slippage,
                bar_funding_pnl=bar_funding_pnl,
                bar_turnover=bar_turnover,
                vol_scale=self._last_vol_scale,
                drawdown_scale=self._last_dd_scale,
                liquidation_clearance=self._hooks.get_liquidation_clearance(),
                prev_equity=self._prev_equity,
                lagged_returns=self._lagged_returns,
                engine_state=self._engine.export_state(),
                now_ms=self._clock.now_ms(),
            )
        )

        # 5. Structured JSON logging & fault-isolated Webhook notifications.
        if drawdown_brake_activated:
            if self._logger is not None:
                self._logger.warning(
                    "drawdown_brake_active",
                    portfolio_name=self._portfolio_config.name,
                    decision_bar_ms=bar_ms,
                    drawdown=snap_post.drawdown,
                    drawdown_half_threshold=risk.drawdown_half_threshold,
                    drawdown_scale=self._last_dd_scale,
                    equity=snap_post.equity,
                    peak_equity=snap_post.peak_equity,
                )
            if self._notifier is not None:
                self._notifier.notify_drawdown_brake(
                    mode=self._mode,
                    portfolio_name=self._portfolio_config.name,
                    decision_bar_ms=bar_ms,
                    account=snap_post,
                    drawdown_half_threshold=risk.drawdown_half_threshold,
                    drawdown_scale=self._last_dd_scale,
                )

        if rebalanced:
            post_positions = self._broker.get_positions()
            slippage_skips = self._hooks.get_slippage_skip_count()
            if self._logger is not None:
                self._logger.info(
                    "rebalance_completed",
                    portfolio_name=self._portfolio_config.name,
                    decision_bar_ms=bar_ms,
                    recovered_from_crash=recovered_from_crash,
                    equity=snap_post.equity,
                    drawdown=snap_post.drawdown,
                    gross_leverage=snap_post.gross_leverage,
                    net_exposure=snap_post.net_exposure,
                    fill_count=len(fills_this_bar),
                    slippage_skip_count=slippage_skips,
                    bar_fees=bar_fees,
                    bar_funding_pnl=bar_funding_pnl,
                    open_positions=len(post_positions),
                )
            if self._notifier is not None:
                self._notifier.notify_rebalance_summary(
                    mode=self._mode,
                    portfolio_name=self._portfolio_config.name,
                    decision_bar_ms=bar_ms,
                    account=snap_post,
                    positions=post_positions,
                    fill_count=len(fills_this_bar),
                    bar_funding_pnl=bar_funding_pnl,
                    attribution=attribution,
                )

        return OnlineBarReport(
            decision_bar_ms=bar_ms,
            skipped_idempotent=False,
            rebalanced=rebalanced,
            fill_count=len(fills_this_bar),
            funding_event_count=len(settled_funding),
            slippage_skip_count=self._hooks.get_slippage_skip_count(),
            recovered_from_crash=recovered_from_crash,
            account_after=snap_post,
            reconciliation=recon,
            kill_switch_triggered=self._kill_switch.active,
            kill_switch_reason=self._kill_switch.reason,
        )


def run_online_loop(
    *,
    session: OnlineSession,
    feed: PublicMainnetFeed,
    ledger: SQLiteAuditLedger,
    shutdown_ctrl: GracefulShutdownController,
    portfolio_name: str,
    max_bars: int | None,
    once: bool,
    has_market_stream: bool,
    stop_requested: Callable[[], bool] | None = None,
    on_bar: Callable[[OnlineBarReport], None] | None = None,
    on_poll_tick: Callable[[], None] | None = None,
    on_cleanup: Callable[[], None] | None = None,
    logger: StructuredJsonLogger | None = None,
    notifier: WebhookNotifier | None = None,
) -> OnlineLoopSummary:
    """Drive the shared Decision Bar loop with stale-feed monitoring and graceful shutdown."""
    reports: list[OnlineBarReport] = []
    processed = 0
    skipped = 0
    rebalance_count = 0
    total_fills = 0
    total_funding = 0
    total_slippage_skips = 0

    def _should_stop() -> bool:
        return shutdown_ctrl.is_stop_requested() or (
            stop_requested is not None and stop_requested()
        )

    try:
        while True:
            if _should_stop():
                break
            if max_bars is not None and processed >= max_bars:
                break
            if on_poll_tick is not None:
                on_poll_tick()

            snapshot = feed.next_decision_bar()
            if snapshot is None:
                freshness = feed.freshness_reference_ms()
                if freshness is not None:
                    ref_ts_ms, ref_bar_ms = freshness
                    stale_report = session.check_feed_freshness(
                        event_received_at_ms=ref_ts_ms,
                        decision_bar_ms=ref_bar_ms,
                    )
                    if stale_report is not None:
                        reports.append(stale_report)
                        total_fills += stale_report.fill_count
                        if on_bar is not None:
                            on_bar(stale_report)
                        break
                if feed.is_exhausted or (once and not has_market_stream):
                    break
                continue

            bar_report = session.process_decision_bar(snapshot)
            if on_poll_tick is not None:
                on_poll_tick()
            reports.append(bar_report)
            if bar_report.skipped_idempotent:
                skipped += 1
            else:
                processed += 1
                if bar_report.rebalanced:
                    rebalance_count += 1
                total_fills += bar_report.fill_count
                total_funding += bar_report.funding_event_count
                total_slippage_skips += bar_report.slippage_skip_count
            if on_bar is not None:
                on_bar(bar_report)
            if bar_report.kill_switch_triggered:
                break
            if once and not has_market_stream:
                break
    except Exception as exc:
        if logger is not None:
            logger.critical(
                "runtime_exception",
                portfolio_name=portfolio_name,
                error_type=type(exc).__name__,
                error_message=str(exc),
                last_decision_bar_ms=session.last_decision_bar_ms,
            )
        if notifier is not None:
            notifier.notify_runtime_exception(
                mode=session.mode,
                portfolio_name=portfolio_name,
                error_type=type(exc).__name__,
                error_message=str(exc),
                decision_bar_ms=session.last_decision_bar_ms,
            )
        raise
    finally:
        if on_cleanup is not None:
            on_cleanup()
        feed.close()
        ledger.checkpoint()
        if logger is not None:
            logger.info(
                "shutdown_completed",
                portfolio_name=portfolio_name,
                signal=shutdown_ctrl.signal_name,
                processed_bars=processed,
                kill_switch_active=session.kill_switch.active,
            )

    status = ledger.build_status_snapshot()
    reconciliation = session.broker.reconcile()
    return OnlineLoopSummary(
        processed_bars=processed,
        skipped_duplicate_bars=skipped,
        rebalance_count=rebalance_count,
        total_fills_this_run=total_fills,
        total_funding_events_this_run=total_funding,
        total_slippage_skips_this_run=total_slippage_skips,
        status=status,
        reconciliation=reconciliation,
        bar_reports=tuple(reports),
    )


def enforce_persisted_kill_switch_before_bootstrap(
    *,
    ledger: SQLiteAuditLedger,
    clock: Clock,
    mode: RuntimeMode,
    portfolio_config: FactorPortfolioConfig,
    kill_switch_config: KillSwitchConfig,
    logger: StructuredJsonLogger | None,
    notifier: WebhookNotifier | None,
) -> RuntimeLedgerState | None:
    """Enforce a persisted Kill-Switch latch before connecting feeds or submitting orders."""
    existing_state = ledger.load_state()
    if existing_state is not None and existing_state.kill_switch_active:
        startup_guard = KillSwitchGuard(
            ledger=ledger,
            clock=clock,
            mode=mode,
            portfolio_name=portfolio_config.name,
            config=kill_switch_config,
            default_drawdown_kill_threshold=portfolio_config.risk_envelope.drawdown_kill_threshold,
            logger=logger,
            notifier=notifier,
        )
        startup_guard.enforce_startup_latch()
    return existing_state


def format_reconciliation_dict(recon: ReconciliationReport) -> dict[str, Any]:
    """Serialize a ReconciliationReport to a JSON-ready dictionary."""
    return {
        "decision_bar_ms": recon.decision_bar_ms,
        "in_sync": recon.in_sync,
        "equity_discrepancy": recon.equity_discrepancy,
        "position_discrepancies": dict(recon.position_discrepancies),
        "notes": list(recon.notes),
    }
