"""Pure-CPU Canary Mode & Live Mode execution runner delegating to shared OnlineSession."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from alphagpt_binance.data.models import DataEndpoints
from alphagpt_binance.data.universe import UniverseConfig
from alphagpt_binance.execution.binance_usdm import (
    BinanceApiError,
    BinanceUsdmConfig,
    BinanceUsdmGateway,
    load_binance_credentials,
)
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    FillReason,
    FillRecord,
    FundingEvent,
    RebalanceResult,
    ReconciliationReport,
)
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
    RuntimeLedgerState,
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
from alphagpt_binance.execution.online_runner import (
    OnlineBarReport,
    OnlineBrokerHooks,
    OnlineSession,
    collect_required_fields,
    enforce_persisted_kill_switch_before_bootstrap,
    format_reconciliation_dict,
    run_online_loop,
)
from alphagpt_binance.portfolio.config import FactorPortfolioConfig
from alphagpt_binance.portfolio.construction import FactorPortfolioEngine
from alphagpt_binance.runtime.clock import Clock, SystemClock
from alphagpt_binance.runtime.http import HttpTransport, HttpTransportError
from alphagpt_binance.runtime.stream import (
    MarketStream,
    MarketStreamError,
    UserAccountUpdateEvent,
    UserDataStream,
    UserListenKeyExpiredEvent,
    UserOrderUpdateEvent,
)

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
    use_dynamic_universe: bool | None = None
    universe_config: UniverseConfig = field(default_factory=UniverseConfig)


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

    @classmethod
    def from_online(cls, report: OnlineBarReport) -> LiveBarReport:
        return cls(
            decision_bar_ms=report.decision_bar_ms,
            skipped_idempotent=report.skipped_idempotent,
            rebalanced=report.rebalanced,
            fill_count=report.fill_count,
            funding_event_count=report.funding_event_count,
            slippage_skip_count=report.slippage_skip_count,
            recovered_from_crash=report.recovered_from_crash,
            account_after=report.account_after,
            reconciliation=report.reconciliation,
            kill_switch_triggered=report.kill_switch_triggered,
            kill_switch_reason=report.kill_switch_reason,
        )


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
            "reconciliation": format_reconciliation_dict(self.reconciliation),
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


def _build_live_hooks(broker: BinanceLiveBroker, ledger: SQLiteAuditLedger) -> OnlineBrokerHooks:
    def _restore(state: RuntimeLedgerState, in_prog: RebalanceJournalEntry | None) -> None:
        # Always restore historical peak_equity and cumulative audit totals from SQLite,
        # including any pre-crash fills persisted for an in-progress bar before crash!
        uncommitted_fees = 0.0
        uncommitted_slip = 0.0
        uncommitted_rpnl = 0.0
        if in_prog is not None and in_prog.decision_bar_ms > state.last_decision_bar_ms:
            uncommitted_fees, uncommitted_slip, uncommitted_rpnl = (
                ledger.sum_uncommitted_fill_totals(in_prog.decision_bar_ms)
            )
        broker.restore_accounting_state(
            decision_bar_ms=state.last_decision_bar_ms,
            peak_equity=state.peak_equity,
            cumulative_fees=state.cumulative_fees + uncommitted_fees,
            cumulative_slippage_cost=state.cumulative_slippage_cost + uncommitted_slip,
            cumulative_funding_pnl=state.cumulative_funding_pnl,
            cumulative_realized_pnl=state.cumulative_realized_pnl + uncommitted_rpnl,
            settled_funding_keys=ledger.load_settled_funding_keys(),
            last_funding_sync_ms=state.last_decision_bar_ms,
        )

    def _sync_before_bar(
        snapshot: DecisionBarSnapshot,
    ) -> tuple[AccountSnapshot, tuple[FundingEvent, ...]]:
        bar_ms = snapshot.decision_bar_ms
        snap_pre = broker.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=True)
        settled = broker.settle_funding(bar_ms, snapshot.funding_settlements)
        if settled:
            snap_pre = broker.sync_from_exchange(decision_bar_ms=bar_ms, update_expected=True)
        return snap_pre, settled

    def _reconcile_superseded(in_prog: RebalanceJournalEntry) -> None:
        broker.reconcile_in_progress_orders(
            decision_bar_ms=in_prog.decision_bar_ms,
            symbols=tuple(sorted(in_prog.target_exposures.keys())),
        )

    def _execute(
        bar_ms: int,
        targets: Mapping[str, float],
        force_syms: Sequence[str],
        reason: FillReason,
        recovering: bool,
    ) -> RebalanceResult:
        return broker.execute_target_exposures(
            bar_ms,
            targets,
            force_flatten_symbols=force_syms,
            reason=reason,
            recovering_in_progress=recovering,
        )

    return OnlineBrokerHooks(
        sync_before_bar=_sync_before_bar,
        execute_rebalance=_execute,
        order_failure_exceptions=(BinanceApiError, CanaryCapExceededError, HttpTransportError),
        get_liquidation_clearance=lambda: 0.0,
        get_slippage_skip_count=lambda: len(broker.last_slippage_skips),
        reconcile_superseded_in_progress=_reconcile_superseded,
        restore_broker_state=_restore,
    )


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
        self._broker = broker
        initial_acct = broker.get_account_snapshot()
        seed_equity = initial_acct.equity if initial_acct.equity > 0.0 else 1.0
        self._session = OnlineSession(
            mode=mode,
            portfolio_config=portfolio_config,
            broker=broker,
            hooks=_build_live_hooks(broker, ledger),
            ledger=ledger,
            clock=clock,
            initial_equity=seed_equity,
            kill_switch_config=kill_switch_config,
            logger=logger,
            notifier=notifier,
            enforce_startup_latch=enforce_startup_latch,
        )

    @property
    def broker(self) -> BinanceLiveBroker:
        return self._broker

    @property
    def engine(self) -> FactorPortfolioEngine:
        return self._session.engine

    @property
    def kill_switch(self) -> KillSwitchGuard:
        return self._session.kill_switch

    @property
    def last_decision_bar_ms(self) -> int:
        return self._session.last_decision_bar_ms

    @property
    def online_session(self) -> OnlineSession:
        return self._session

    def process_decision_bar(self, snapshot: DecisionBarSnapshot) -> LiveBarReport:
        """Process one closed Decision Bar causally with Binance as single source of truth."""
        return LiveBarReport.from_online(self._session.process_decision_bar(snapshot))


class _UserStreamManager:
    """Manages listenKey keepalive, non-blocking event consumption, and expiry reconnection."""

    def __init__(
        self,
        *,
        gateway: BinanceUsdmGateway,
        user_stream: UserDataStream,
        clock: Clock,
        portfolio_name: str,
        logger: StructuredJsonLogger | None,
    ) -> None:
        self._gateway = gateway
        self._user_stream = user_stream
        self._clock = clock
        self._portfolio_name = portfolio_name
        self._logger = logger
        self._listen_key: str | None = None
        self._last_keepalive_ms: int = clock.now_ms()

    def start(self) -> None:
        self._listen_key = self._gateway.create_listen_key()
        self._user_stream.connect(self._listen_key)
        self._last_keepalive_ms = self._clock.now_ms()

    def _reconnect_fresh_key(self) -> None:
        new_key = self._gateway.create_listen_key()
        self._user_stream.connect(new_key)
        self._listen_key = new_key
        self._last_keepalive_ms = self._clock.now_ms()
        if self._logger is not None:
            self._logger.info(
                "user_stream_reconnected",
                portfolio_name=self._portfolio_name,
            )

    def poll(self) -> None:
        if (
            self._listen_key is not None
            and self._clock.now_ms() - self._last_keepalive_ms >= _LISTEN_KEY_KEEPALIVE_INTERVAL_MS
        ):
            self._gateway.keepalive_listen_key(self._listen_key)
            self._last_keepalive_ms = self._clock.now_ms()

        while True:
            try:
                event = self._user_stream.next_event(timeout_seconds=0.0)
            except MarketStreamError as exc:
                if self._logger is not None:
                    self._logger.warning(
                        "user_stream_error",
                        portfolio_name=self._portfolio_name,
                        error=str(exc),
                    )
                with contextlib.suppress(Exception):
                    self._reconnect_fresh_key()
                return

            if event is None:
                return

            if isinstance(event, UserListenKeyExpiredEvent):
                if self._logger is not None:
                    self._logger.warning(
                        "user_stream_listen_key_expired",
                        portfolio_name=self._portfolio_name,
                        event_time_ms=event.event_time_ms,
                    )
                self._reconnect_fresh_key()
                continue

            if isinstance(event, UserOrderUpdateEvent):
                if self._logger is not None:
                    self._logger.info(
                        "user_stream_order_update",
                        portfolio_name=self._portfolio_name,
                        symbol=event.symbol,
                        client_order_id=event.client_order_id,
                        exchange_order_id=event.exchange_order_id,
                        side=event.side,
                        status=event.status,
                        reduce_only=event.reduce_only,
                        executed_qty=event.executed_qty,
                        avg_price=event.avg_price,
                        commission=event.commission,
                        realized_pnl=event.realized_pnl,
                        event_time_ms=event.event_time_ms,
                    )
                continue

            if isinstance(event, UserAccountUpdateEvent) and self._logger is not None:
                self._logger.info(
                    "user_stream_account_update",
                    portfolio_name=self._portfolio_name,
                    event_time_ms=event.event_time_ms,
                    wallet_balances=dict(event.wallet_balances),
                    position_count=len(event.positions),
                )

    def close(self) -> None:
        self._user_stream.close()
        if self._listen_key is not None:
            with contextlib.suppress(Exception):
                self._gateway.close_listen_key(self._listen_key)
            self._listen_key = None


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

    required_fields = collect_required_fields(portfolio_config)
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

        existing_state = enforce_persisted_kill_switch_before_bootstrap(
            ledger=ledger,
            clock=clock,
            mode=config.mode,
            portfolio_config=portfolio_config,
            kill_switch_config=config.kill_switch,
            logger=logger,
            notifier=resolved_notifier,
        )

        wait_fn: Callable[[float], None] | None = (
            (lambda secs: _wait_interruptible(shutdown_ctrl, secs))
            if isinstance(clock, SystemClock)
            else None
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
                use_dynamic_universe=config.use_dynamic_universe,
                universe_config=config.universe_config,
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

        live_session = LiveSession(
            mode=config.mode,
            portfolio_config=portfolio_config,
            broker=broker,
            ledger=ledger,
            clock=clock,
            kill_switch_config=config.kill_switch,
            logger=logger,
            notifier=resolved_notifier,
        )

        user_mgr: _UserStreamManager | None = None
        if user_stream is not None:
            user_mgr = _UserStreamManager(
                gateway=gateway,
                user_stream=user_stream,
                clock=clock,
                portfolio_name=portfolio_config.name,
                logger=logger,
            )
            user_mgr.start()

        if logger is not None:
            logger.info(
                "session_started",
                portfolio_name=portfolio_config.name,
                ledger_path=str(config.ledger_path),
                symbols=list(feed.symbols),
                resume_from_bar_ms=resume_bar_ms,
                recovered_in_progress_bar_ms=preflight.recovered_in_progress_bar_ms,
            )

        bar_cb: Callable[[OnlineBarReport], None] | None = (
            (lambda rep: on_bar(LiveBarReport.from_online(rep))) if on_bar is not None else None
        )
        summary = run_online_loop(
            session=live_session.online_session,
            feed=feed,
            ledger=ledger,
            shutdown_ctrl=shutdown_ctrl,
            portfolio_name=portfolio_config.name,
            max_bars=config.max_bars,
            once=config.once,
            has_market_stream=market_stream is not None,
            stop_requested=stop_requested,
            on_bar=bar_cb,
            on_poll_tick=user_mgr.poll if user_mgr is not None else None,
            on_cleanup=user_mgr.close if user_mgr is not None else None,
            logger=logger,
            notifier=resolved_notifier,
        )

    return LiveSessionResult(
        mode=config.mode,
        portfolio_name=portfolio_config.name,
        ledger_path=str(config.ledger_path),
        preflight=preflight,
        processed_bars=summary.processed_bars,
        skipped_duplicate_bars=summary.skipped_duplicate_bars,
        rebalance_count=summary.rebalance_count,
        total_fills_this_run=summary.total_fills_this_run,
        total_funding_events_this_run=summary.total_funding_events_this_run,
        total_slippage_skips_this_run=summary.total_slippage_skips_this_run,
        status=summary.status,
        reconciliation=summary.reconciliation,
        bar_reports=tuple(LiveBarReport.from_online(r) for r in summary.bar_reports),
    )


def _wait_interruptible(shutdown_ctrl: GracefulShutdownController, secs: float) -> None:
    shutdown_ctrl.wait(secs)
