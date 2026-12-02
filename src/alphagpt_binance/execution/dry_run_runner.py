"""Pure-CPU online Dry-Run Mode execution runner delegating to shared OnlineSession."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

from alphagpt_binance.data.models import DataEndpoints
from alphagpt_binance.data.universe import UniverseConfig
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    CostModelConfig,
    FillReason,
    FundingEvent,
    RebalanceResult,
    ReconciliationReport,
)
from alphagpt_binance.execution.dry_run_broker import DryRunBroker, DryRunBrokerConfig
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
from alphagpt_binance.runtime.http import HttpTransport
from alphagpt_binance.runtime.stream import MarketStream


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
    kill_switch: KillSwitchConfig = field(default_factory=KillSwitchConfig)
    webhook: WebhookConfig | None = None
    acknowledge_kill_switch_note: str | None = None
    rebaseline_peak_equity: bool = False
    use_dynamic_universe: bool | None = None
    universe_config: UniverseConfig = field(default_factory=UniverseConfig)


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
    kill_switch_triggered: bool = False
    kill_switch_reason: str | None = None

    @classmethod
    def from_online(cls, report: OnlineBarReport) -> DryRunBarReport:
        return cls(
            decision_bar_ms=report.decision_bar_ms,
            skipped_idempotent=report.skipped_idempotent,
            rebalanced=report.rebalanced,
            fill_count=report.fill_count,
            funding_event_count=report.funding_event_count,
            account_after=report.account_after,
            reconciliation=report.reconciliation,
            kill_switch_triggered=report.kill_switch_triggered,
            kill_switch_reason=report.kill_switch_reason,
        )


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
            "reconciliation": format_reconciliation_dict(self.reconciliation),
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


def _build_dry_run_hooks(broker: DryRunBroker, ledger: SQLiteAuditLedger) -> OnlineBrokerHooks:
    def _restore(state: RuntimeLedgerState, _in_prog: RebalanceJournalEntry | None) -> None:
        if state.last_decision_bar_ms <= 0:
            return
        broker.restore_state(
            decision_bar_ms=state.last_decision_bar_ms,
            wallet_balance=state.wallet_balance,
            peak_equity=state.peak_equity,
            positions=ledger.load_positions(),
            liquidated=state.liquidated,
            liquidation_count=state.liquidation_count,
            liquidation_clearance=state.liquidation_clearance,
            cumulative_fees=state.cumulative_fees,
            cumulative_slippage_cost=state.cumulative_slippage_cost,
            cumulative_funding_pnl=state.cumulative_funding_pnl,
            cumulative_realized_pnl=state.cumulative_realized_pnl,
            fills=ledger.load_fills(),
            funding_events=ledger.load_funding_events(),
            settled_funding_keys=ledger.load_settled_funding_keys(),
        )

    def _sync_before_bar(
        snapshot: DecisionBarSnapshot,
    ) -> tuple[AccountSnapshot, tuple[FundingEvent, ...]]:
        broker.advance_bar(
            snapshot.decision_bar_ms,
            snapshot.market_states,
            book_tickers=snapshot.book_tickers if snapshot.book_tickers else None,
        )
        settled = broker.settle_funding(snapshot.decision_bar_ms, snapshot.funding_settlements)
        return broker.get_account_snapshot(), settled

    def _execute(
        bar_ms: int,
        targets: Mapping[str, float],
        force_syms: Sequence[str],
        reason: FillReason,
        _recovering: bool,
    ) -> RebalanceResult:
        return broker.execute_target_exposures(
            bar_ms,
            targets,
            force_flatten_symbols=force_syms,
            reason=reason,
        )

    return OnlineBrokerHooks(
        sync_before_bar=_sync_before_bar,
        execute_rebalance=_execute,
        order_failure_exceptions=(Exception,),
        get_liquidation_clearance=lambda: broker.liquidation_clearance,
        restore_broker_state=_restore,
    )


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
        kill_switch_config: KillSwitchConfig | None = None,
        logger: StructuredJsonLogger | None = None,
        notifier: WebhookNotifier | None = None,
        enforce_startup_latch: bool = True,
    ) -> None:
        self._broker = broker
        self._session = OnlineSession(
            mode="dry-run",
            portfolio_config=portfolio_config,
            broker=broker,
            hooks=_build_dry_run_hooks(broker, ledger),
            ledger=ledger,
            clock=clock,
            initial_equity=initial_equity,
            kill_switch_config=kill_switch_config,
            logger=logger,
            notifier=notifier,
            enforce_startup_latch=enforce_startup_latch,
        )

    @property
    def broker(self) -> DryRunBroker:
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

    def process_decision_bar(self, snapshot: DecisionBarSnapshot) -> DryRunBarReport:
        """Process one closed Decision Bar causally and commit atomically to SQLite."""
        return DryRunBarReport.from_online(self._session.process_decision_bar(snapshot))


def run_dry_run(
    portfolio_config: FactorPortfolioConfig,
    config: DryRunConfig,
    *,
    http: HttpTransport,
    clock: Clock,
    market_stream: MarketStream | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_bar: Callable[[DryRunBarReport], None] | None = None,
    log_stream: TextIO | None = None,
    notifier: WebhookNotifier | None = None,
    install_signal_handlers: bool = False,
) -> DryRunSessionResult:
    """Execute a locked Factor Portfolio in pure-CPU Mainnet-feed Dry-Run Mode."""
    logger: StructuredJsonLogger | None = (
        StructuredJsonLogger(clock=clock, mode="dry-run", stream=log_stream)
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
            mode="dry-run",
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

        broker = DryRunBroker(
            specs=feed.contract_specs,
            brackets=feed.margin_brackets,
            config=DryRunBrokerConfig(
                initial_equity=config.initial_equity,
                cost_model=config.cost_model,
                use_bbo_fills=config.use_bbo_fills,
            ),
        )
        dry_session = DryRunSession(
            portfolio_config=portfolio_config,
            broker=broker,
            ledger=ledger,
            clock=clock,
            initial_equity=config.initial_equity,
            kill_switch_config=config.kill_switch,
            logger=logger,
            notifier=resolved_notifier,
        )

        if logger is not None:
            logger.info(
                "session_started",
                portfolio_name=portfolio_config.name,
                ledger_path=str(config.ledger_path),
                symbols=list(feed.symbols),
                resume_from_bar_ms=resume_bar_ms,
            )

        bar_cb: Callable[[OnlineBarReport], None] | None = (
            (lambda rep: on_bar(DryRunBarReport.from_online(rep))) if on_bar is not None else None
        )
        summary = run_online_loop(
            session=dry_session.online_session,
            feed=feed,
            ledger=ledger,
            shutdown_ctrl=shutdown_ctrl,
            portfolio_name=portfolio_config.name,
            max_bars=config.max_bars,
            once=config.once,
            has_market_stream=market_stream is not None,
            stop_requested=stop_requested,
            on_bar=bar_cb,
            logger=logger,
            notifier=resolved_notifier,
        )

    return DryRunSessionResult(
        mode="dry-run",
        portfolio_name=portfolio_config.name,
        ledger_path=str(config.ledger_path),
        processed_bars=summary.processed_bars,
        skipped_duplicate_bars=summary.skipped_duplicate_bars,
        rebalance_count=summary.rebalance_count,
        total_fills_this_run=summary.total_fills_this_run,
        total_funding_events_this_run=summary.total_funding_events_this_run,
        status=summary.status,
        reconciliation=summary.reconciliation,
        bar_reports=tuple(DryRunBarReport.from_online(r) for r in summary.bar_reports),
    )


def _wait_interruptible(shutdown_ctrl: GracefulShutdownController, secs: float) -> None:
    shutdown_ctrl.wait(secs)
