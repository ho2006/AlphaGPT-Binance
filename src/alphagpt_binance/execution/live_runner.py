"""Pure-CPU Canary Mode & Live Mode execution runner with crash recovery and Kill-Switch."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import numpy.typing as npt

from alphagpt_binance.data.models import HOUR_MS, DataEndpoints
from alphagpt_binance.execution.backtest_runner import _build_macro_reference_series
from alphagpt_binance.execution.binance_usdm import (
    BinanceApiError,
    BinanceUsdmConfig,
    BinanceUsdmGateway,
    load_binance_credentials,
)
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    ExecutionError,
    FillRecord,
    ReconciliationReport,
)
from alphagpt_binance.execution.dry_run_runner import _collect_required_fields
from alphagpt_binance.execution.feed import (
    DecisionBarSnapshot,
    PublicMainnetFeed,
    PublicMainnetFeedConfig,
)
from alphagpt_binance.execution.kill_switch import (
    KillSwitchConfig,
    KillSwitchGuard,
    acknowledge_kill_switch,
)
from alphagpt_binance.execution.ledger import (
    RebalanceJournalEntry,
    RuntimeStatusSnapshot,
    SQLiteAuditLedger,
)
from alphagpt_binance.execution.lifecycle import GracefulShutdownController
from alphagpt_binance.execution.live_broker import (
    BinanceLiveBroker,
    CanaryCapExceededError,
    LiveBrokerConfig,
    LiveMode,
    PreflightReport,
)
from alphagpt_binance.execution.observability import (
    StructuredJsonLogger,
    WebhookConfig,
    WebhookNotifier,
)
from alphagpt_binance.factors.cpu import evaluate_factor_catalog
from alphagpt_binance.portfolio.config import FactorPortfolioConfig
from alphagpt_binance.portfolio.construction import (
    BarAttribution,
    FactorPortfolioEngine,
    compute_causal_macro_offset,
    compute_lagged_annual_volatility,
)
from alphagpt_binance.runtime.clock import Clock, SystemClock
from alphagpt_binance.runtime.http import HttpTransport, HttpTransportError
from alphagpt_binance.runtime.stream import MarketStream, UserDataStream

_LISTEN_KEY_KEEPALIVE_INTERVAL_MS: int = 30 * 60 * 1000


@dataclass(frozen=True, slots=True)
class LiveRunConfig:
    """Configuration for executing a Factor Portfolio in Canary Mode or Live Mode."""

    mode: LiveMode = "canary"
    ledger_path: Path = Path(".runtime/canary.sqlite")
    symbols: tuple[str, ...] | None = None
    store_dir: Path | None = None
    endpoints: DataEndpoints = field(default_factory=DataEndpoints)
    warmup_bars: int = 168
    poll_interval_seconds: float = 5.0
    max_bars: int | None = None
    once: bool = False
    broker: LiveBrokerConfig = field(default_factory=LiveBrokerConfig)
    gateway: BinanceUsdmConfig = field(default_factory=BinanceUsdmConfig)
    kill_switch: KillSwitchConfig = field(default_factory=KillSwitchConfig)
    webhook: WebhookConfig | None = None
    acknowledge_kill_switch_note: str | None = None
    rebaseline_peak_equity: bool = False


@dataclass(frozen=True, slots=True)
class LiveBarReport:
    """Per-Decision-Bar execution outcome emitted by LiveSession."""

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
class LiveSessionResult:
    """Summary of a completed or bounded Canary Mode / Live Mode execution session."""

    mode: LiveMode
    portfolio_name: str
    ledger_path: str
    preflight: PreflightReport
    processed_bars: int
    skipped_duplicate_bars: int
    rebalance_count: int
    total_fills_this_run: int
    total_funding_events_this_run: int
    total_slippage_skips_this_run: int
    status: RuntimeStatusSnapshot
    reconciliation: ReconciliationReport
    bar_reports: tuple[LiveBarReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "portfolio_name": self.portfolio_name,
            "ledger_path": self.ledger_path,
            "preflight": {
                "passed": self.preflight.passed,
                "one_way_mode": self.preflight.one_way_mode,
                "cross_margin_verified": self.preflight.cross_margin_verified,
                "unmanaged_positions": list(self.preflight.unmanaged_positions),
                "configured_leverage": dict(self.preflight.configured_leverage),
                "recovered_in_progress_bar_ms": self.preflight.recovered_in_progress_bar_ms,
            },
            "processed_bars": self.processed_bars,
            "skipped_duplicate_bars": self.skipped_duplicate_bars,
            "rebalance_count": self.rebalance_count,
            "total_fills_this_run": self.total_fills_this_run,
            "total_funding_events_this_run": self.total_funding_events_this_run,
            "total_slippage_skips_this_run": self.total_slippage_skips_this_run,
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
        mode_label = "Canary Mode" if self.mode == "canary" else "Live Mode"
        header = (
            f"{mode_label} finished | Factor Portfolio={self.portfolio_name} | "
            f"processed_bars={self.processed_bars} | "
            f"skipped_duplicates={self.skipped_duplicate_bars} | "
            f"rebalances={self.rebalance_count} | "
            f"fills={self.total_fills_this_run} | "
            f"slippage_skips={self.total_slippage_skips_this_run} | "
            f"funding_events={self.total_funding_events_this_run} | "
            f"reconcile={'in_sync' if self.reconciliation.in_sync else 'MISMATCH'}\n"
        )
        return header + self.status.format_text_report()


class LiveSession:
    """Stateful, crash-recoverable Canary/Live execution engine sharing exact Factor logic."""

    def __init__(
        self,
        *,
        mode: LiveMode,
        portfolio_config: FactorPortfolioConfig,
        broker: BinanceLiveBroker,
        ledger: SQLiteAuditLedger,
        clock: Clock,
        kill_switch_config: KillSwitchConfig | None = None,
        logger: StructuredJsonLogger | None = None,
        notifier: WebhookNotifier | None = None,
        enforce_startup_latch: bool = True,
    ) -> None:
        self._mode: LiveMode = mode
        self._portfolio_config = portfolio_config
        self._broker = broker
        self._ledger = ledger
        self._clock = clock
        self._logger = logger
        self._notifier = notifier
        self._engine = FactorPortfolioEngine(portfolio_config)

        initial_acct = self._broker.get_account_snapshot()
        seed_equity = initial_acct.equity if initial_acct.equity > 0.0 else 1.0
        state = self._ledger.initialize_or_load(
            mode=mode,
            portfolio_config=portfolio_config,
            initial_equity=seed_equity,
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

        # Always restore historical peak_equity and cumulative audit totals from SQLite
        # (even when last_decision_bar_ms == 0, e.g. crash during the very first rebalance!).
        self._broker.restore_accounting_state(
            decision_bar_ms=state.last_decision_bar_ms,
            peak_equity=state.peak_equity,
            cumulative_fees=state.cumulative_fees,
            cumulative_slippage_cost=state.cumulative_slippage_cost,
            cumulative_funding_pnl=state.cumulative_funding_pnl,
            cumulative_realized_pnl=state.cumulative_realized_pnl,
            settled_funding_keys=self._ledger.load_settled_funding_keys(),
            last_funding_sync_ms=state.last_decision_bar_ms,
        )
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
    def broker(self) -> BinanceLiveBroker:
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
        funding_events: tuple[Any, ...],
        bar_funding_pnl: float,
        attribution: BarAttribution | None,
        recovered_from_crash: bool,
        recon: ReconciliationReport | None = None,
    ) -> LiveBarReport:
        self._engine.latch_kill_switch()
        snap_post = self._broker.get_account_snapshot()
        self._prev_equity = snap_post.equity
        self._last_decision_bar_ms = bar_ms
        self._has_processed_bar = True
        self._in_progress_rebalance = None

        bar_fees = sum(f.fee for f in flatten_fills)
        bar_slippage = sum(f.slippage_cost for f in flatten_fills)
        bar_turnover = (
            sum(f.notional for f in flatten_fills) / snap_post.equity
            if snap_post.equity > 0.0
            else 0.0
        )
        self._ledger.commit_decision_bar(
            decision_bar_ms=bar_ms,
            account=snap_post,
            positions=self._broker.get_positions(),
            fills=(),
            funding_events=funding_events,
            attribution=attribution,
            rebalanced=flattened,
            bar_fees=bar_fees,
            bar_slippage_cost=bar_slippage,
            bar_funding_pnl=bar_funding_pnl,
            bar_turnover=bar_turnover,
            vol_scale=self._last_vol_scale,
            drawdown_scale=0.0,
            liquidation_clearance=0.0,
            prev_equity=self._prev_equity,
            lagged_returns=self._lagged_returns,
            engine_state=self._engine.export_state(),
            now_ms=self._clock.now_ms(),
            kill_switch_triggered=True,
            kill_switch_reason=ks_reason,
        )
        return LiveBarReport(
            decision_bar_ms=bar_ms,
            skipped_idempotent=False,
            rebalanced=flattened,
            fill_count=len(flatten_fills),
            funding_event_count=len(funding_events),
            slippage_skip_count=len(self._broker.last_slippage_skips),
            recovered_from_crash=recovered_from_crash,
            account_after=snap_post,
            reconciliation=recon if recon is not None else self._broker.reconcile(),
            kill_switch_triggered=True,
            kill_switch_reason=ks_reason,
        )

    def process_decision_bar(self, snapshot: DecisionBarSnapshot) -> LiveBarReport:
        """Process one closed Decision Bar causally with Binance as single source of truth."""
        self._kill_switch.enforce_startup_latch()

        bar_ms = snapshot.decision_bar_ms
        recovering_bar = (
            self._in_progress_rebalance is not None
            and self._in_progress_rebalance.decision_bar_ms == bar_ms
        )
        if bar_ms <= self._last_decision_bar_ms and not recovering_bar:
            return LiveBarReport(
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
                recovered_from_crash=recovering_bar,
            )

        # 1. Sync authoritative balances/positions & Funding Settlement from Binance.
        snap_pre = self._broker.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=True)
        settled_funding = self._broker.settle_funding(bar_ms, snapshot.funding_settlements)
        bar_funding_pnl = sum(ev.cash_flow for ev in settled_funding)
        if settled_funding:
            snap_pre = self._broker.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=True)

        # 2. Record lagged hourly return (identical to BacktestBroker / DryRunBroker).
        if self._has_processed_bar:
            if self._prev_equity > 0.0:
                self._lagged_returns.append((snap_pre.equity / self._prev_equity) - 1.0)
            else:
                self._lagged_returns.append(0.0)

        # 2b. Automated hard-drawdown Kill-Switch guard (honors persisted peak_equity!).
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
                recovered_from_crash=recovering_bar,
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

        if recovering_bar or is_cadence_bar or exited_held or urgent_dd_half or urgent_kill:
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

            if recovering_bar and self._in_progress_rebalance is not None:
                exec_targets = {
                    sym: exp
                    for sym, exp in self._in_progress_rebalance.target_exposures.items()
                    if sym in snapshot.market_states
                }
                exec_force = tuple(
                    sym for sym in decision.force_flattened_symbols if sym in snapshot.market_states
                )
            else:
                exec_targets = {
                    sym: exp
                    for sym, exp in decision.target_exposures.items()
                    if sym in snapshot.market_states
                }
                exec_force = tuple(
                    sym for sym in decision.force_flattened_symbols if sym in snapshot.market_states
                )
                # Persist in-progress rebalance journal BEFORE submitting any order!
                self._ledger.begin_rebalance(
                    decision_bar_ms=bar_ms,
                    target_exposures=exec_targets,
                    now_ms=self._clock.now_ms(),
                )

            try:
                rebal_res = self._broker.execute_target_exposures(
                    bar_ms,
                    exec_targets,
                    force_flatten_symbols=exec_force,
                    reason="kill_switch" if decision.kill_switch_triggered else "rebalance",
                    recovering_in_progress=recovering_bar,
                )
            except (BinanceApiError, CanaryCapExceededError, HttpTransportError) as exc:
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
                        recovered_from_crash=recovering_bar,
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
                fill_order_ids = self._broker.last_fill_order_ids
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

        # 4. Reconcile post-rebalance exchange state; mismatch triggers Kill-Switch + alert.
        recon = self._broker.reconcile()
        recon_ks = self._kill_switch.check_reconciliation(recon, broker=self._broker)
        if recon_ks is not None:
            self._engine.latch_kill_switch()
            snap_post = self._broker.get_account_snapshot()
            self._prev_equity = snap_post.equity
            self._last_decision_bar_ms = bar_ms
            self._has_processed_bar = True
            self._in_progress_rebalance = None
            self._ledger.commit_decision_bar(
                decision_bar_ms=bar_ms,
                account=snap_post,
                positions=self._broker.get_positions(),
                fills=fills_this_bar,
                fill_order_ids=fill_order_ids,
                funding_events=settled_funding,
                attribution=attribution,
                rebalanced=rebalanced or recon_ks.flattened,
                bar_fees=bar_fees + sum(f.fee for f in recon_ks.flatten_fills),
                bar_slippage_cost=bar_slippage
                + sum(f.slippage_cost for f in recon_ks.flatten_fills),
                bar_funding_pnl=bar_funding_pnl,
                bar_turnover=bar_turnover,
                vol_scale=self._last_vol_scale,
                drawdown_scale=0.0,
                liquidation_clearance=0.0,
                prev_equity=self._prev_equity,
                lagged_returns=self._lagged_returns,
                engine_state=self._engine.export_state(),
                now_ms=self._clock.now_ms(),
                kill_switch_triggered=True,
                kill_switch_reason=recon_ks.reason,
            )
            return LiveBarReport(
                decision_bar_ms=bar_ms,
                skipped_idempotent=False,
                rebalanced=rebalanced or recon_ks.flattened,
                fill_count=len(fills_this_bar) + len(recon_ks.flatten_fills),
                funding_event_count=len(settled_funding),
                slippage_skip_count=len(self._broker.last_slippage_skips),
                recovered_from_crash=recovering_bar,
                account_after=snap_post,
                reconciliation=recon,
                kill_switch_triggered=True,
                kill_switch_reason=recon_ks.reason,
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
            decision_bar_ms=bar_ms,
            account=snap_post,
            positions=self._broker.get_positions(),
            fills=fills_this_bar,
            fill_order_ids=fill_order_ids,
            funding_events=settled_funding,
            attribution=attribution,
            rebalanced=rebalanced,
            bar_fees=bar_fees,
            bar_slippage_cost=bar_slippage,
            bar_funding_pnl=bar_funding_pnl,
            bar_turnover=bar_turnover,
            vol_scale=self._last_vol_scale,
            drawdown_scale=self._last_dd_scale,
            liquidation_clearance=0.0,
            prev_equity=self._prev_equity,
            lagged_returns=self._lagged_returns,
            engine_state=self._engine.export_state(),
            now_ms=self._clock.now_ms(),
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
            if self._logger is not None:
                self._logger.info(
                    "rebalance_completed",
                    portfolio_name=self._portfolio_config.name,
                    decision_bar_ms=bar_ms,
                    recovered_from_crash=recovering_bar,
                    equity=snap_post.equity,
                    drawdown=snap_post.drawdown,
                    gross_leverage=snap_post.gross_leverage,
                    net_exposure=snap_post.net_exposure,
                    fill_count=len(fills_this_bar),
                    slippage_skip_count=len(self._broker.last_slippage_skips),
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

        return LiveBarReport(
            decision_bar_ms=bar_ms,
            skipped_idempotent=False,
            rebalanced=rebalanced,
            fill_count=len(fills_this_bar),
            funding_event_count=len(settled_funding),
            slippage_skip_count=len(self._broker.last_slippage_skips),
            recovered_from_crash=recovering_bar,
            account_after=snap_post,
            reconciliation=recon,
            kill_switch_triggered=self._kill_switch.active,
            kill_switch_reason=self._kill_switch.reason,
        )


def run_live_trading(
    portfolio_config: FactorPortfolioConfig,
    config: LiveRunConfig,
    *,
    http: HttpTransport,
    clock: Clock,
    environ: Mapping[str, str] | None = None,
    market_stream: MarketStream | None = None,
    user_stream: UserDataStream | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_bar: Callable[[LiveBarReport], None] | None = None,
    log_stream: TextIO | None = None,
    notifier: WebhookNotifier | None = None,
    install_signal_handlers: bool = False,
) -> LiveSessionResult:
    """Execute a locked Factor Portfolio in pure-CPU Canary Mode or Live Mode."""
    credentials = load_binance_credentials(environ)
    logger: StructuredJsonLogger | None = (
        StructuredJsonLogger(clock=clock, mode=config.mode, stream=log_stream)
        if log_stream is not None
        else None
    )
    resolved_notifier: WebhookNotifier | None = notifier
    if resolved_notifier is None and config.webhook is not None and config.webhook.enabled:
        resolved_notifier = WebhookNotifier(
            http=http,
            clock=clock,
            config=config.webhook,
            logger=logger,
        )

    required_fields = _collect_required_fields(portfolio_config)
    gateway_cfg = BinanceUsdmConfig(
        rest_base_url=config.endpoints.rest_base_url,
        recv_window_ms=config.gateway.recv_window_ms,
        request_timeout_seconds=config.gateway.request_timeout_seconds,
        max_retries=config.gateway.max_retries,
        initial_backoff_seconds=config.gateway.initial_backoff_seconds,
        max_backoff_seconds=config.gateway.max_backoff_seconds,
        weight_soft_limit=config.gateway.weight_soft_limit,
    )
    gateway = BinanceUsdmGateway(
        http=http,
        clock=clock,
        credentials=credentials,
        config=gateway_cfg,
    )
    broker_cfg = LiveBrokerConfig(
        mode=config.mode,
        max_bbo_mark_deviation=config.broker.max_bbo_mark_deviation,
        symbol_leverage_cap=config.broker.symbol_leverage_cap,
        canary_max_order_notional=config.broker.canary_max_order_notional,
        canary_max_total_notional=config.broker.canary_max_total_notional,
        reconciliation_qty_tolerance=config.broker.reconciliation_qty_tolerance,
        reconciliation_equity_tolerance_ratio=config.broker.reconciliation_equity_tolerance_ratio,
        reconciliation_equity_tolerance_usdt=config.broker.reconciliation_equity_tolerance_usdt,
    )

    with (
        GracefulShutdownController(
            logger=logger, install_signals=install_signal_handlers
        ) as shutdown_ctrl,
        SQLiteAuditLedger(config.ledger_path) as ledger,
    ):
        if config.acknowledge_kill_switch_note is not None:
            acknowledge_kill_switch(
                ledger,
                clock=clock,
                operator_note=config.acknowledge_kill_switch_note,
                rebaseline_peak_equity=config.rebaseline_peak_equity,
                logger=logger,
            )

        existing_state = ledger.load_state()
        if existing_state is not None and existing_state.kill_switch_active:
            startup_guard = KillSwitchGuard(
                ledger=ledger,
                clock=clock,
                mode=config.mode,
                portfolio_name=portfolio_config.name,
                config=config.kill_switch,
                default_drawdown_kill_threshold=portfolio_config.risk_envelope.drawdown_kill_threshold,
                logger=logger,
                notifier=resolved_notifier,
            )
            startup_guard.enforce_startup_latch()

        def _wait_interruptible(secs: float) -> None:
            shutdown_ctrl.wait(secs)

        wait_fn: Callable[[float], None] | None = (
            _wait_interruptible if isinstance(clock, SystemClock) else None
        )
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
            wait_fn=wait_fn,
        )

        resume_bar_ms = existing_state.last_decision_bar_ms if existing_state is not None else 0
        feed.bootstrap(resume_from_bar_ms=resume_bar_ms)

        def _persist_live_fill(fill: FillRecord, ex_id: str, cl_id: str) -> None:
            ledger.record_fill_if_new(
                fill,
                exchange_order_id=ex_id or None,
                client_order_id=cl_id or None,
                now_ms=clock.now_ms(),
            )

        broker = BinanceLiveBroker(
            gateway=gateway,
            http=http,
            clock=clock,
            specs=feed.contract_specs,
            brackets=feed.margin_brackets,
            endpoints=config.endpoints,
            config=broker_cfg,
            ledger=ledger,
            logger=logger,
            notifier=resolved_notifier,
            on_fill=_persist_live_fill,
            portfolio_name=portfolio_config.name,
        )

        # Dedicated-account startup preflight (ADR-0005) BEFORE submitting any order.
        preflight = broker.run_preflight(symbols=feed.symbols)

        session = LiveSession(
            mode=config.mode,
            portfolio_config=portfolio_config,
            broker=broker,
            ledger=ledger,
            clock=clock,
            kill_switch_config=config.kill_switch,
            logger=logger,
            notifier=resolved_notifier,
        )

        listen_key: str | None = None
        last_keepalive_ms: int = clock.now_ms()
        if user_stream is not None:
            listen_key = gateway.create_listen_key()
            user_stream.connect(listen_key)

        reports: list[LiveBarReport] = []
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

        if logger is not None:
            logger.info(
                "session_started",
                portfolio_name=portfolio_config.name,
                ledger_path=str(config.ledger_path),
                symbols=list(feed.symbols),
                resume_from_bar_ms=resume_bar_ms,
                recovered_in_progress_bar_ms=preflight.recovered_in_progress_bar_ms,
            )

        try:
            while True:
                if _should_stop():
                    break
                if config.max_bars is not None and processed >= config.max_bars:
                    break
                if (
                    listen_key is not None
                    and clock.now_ms() - last_keepalive_ms >= _LISTEN_KEY_KEEPALIVE_INTERVAL_MS
                ):
                    gateway.keepalive_listen_key(listen_key)
                    last_keepalive_ms = clock.now_ms()

                snapshot = feed.next_decision_bar()
                if snapshot is None:
                    if market_stream is not None or config.once:
                        break
                    continue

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
                    total_slippage_skips += bar_report.slippage_skip_count
                if on_bar is not None:
                    on_bar(bar_report)
                if bar_report.kill_switch_triggered:
                    break
                if config.once and market_stream is None:
                    break
        except Exception as exc:
            if logger is not None:
                logger.critical(
                    "runtime_exception",
                    portfolio_name=portfolio_config.name,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    last_decision_bar_ms=session.last_decision_bar_ms,
                )
            if resolved_notifier is not None:
                resolved_notifier.notify_runtime_exception(
                    mode=config.mode,
                    portfolio_name=portfolio_config.name,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    decision_bar_ms=session.last_decision_bar_ms,
                )
            raise
        finally:
            if user_stream is not None:
                user_stream.close()
            if listen_key is not None:
                with contextlib.suppress(Exception):
                    gateway.close_listen_key(listen_key)
            feed.close()
            ledger.checkpoint()
            if logger is not None:
                logger.info(
                    "shutdown_completed",
                    portfolio_name=portfolio_config.name,
                    signal=shutdown_ctrl.signal_name,
                    processed_bars=processed,
                    kill_switch_active=session.kill_switch.active,
                )

        status = ledger.build_status_snapshot()
        reconciliation = broker.reconcile()

    return LiveSessionResult(
        mode=config.mode,
        portfolio_name=portfolio_config.name,
        ledger_path=str(config.ledger_path),
        preflight=preflight,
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
