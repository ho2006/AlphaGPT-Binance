"""Graceful SIGTERM/SIGINT signal lifecycle controller for 7x24 trading processes."""

from __future__ import annotations

import signal
import threading
from types import FrameType, TracebackType
from typing import Any

from alphagpt_binance.execution.observability import StructuredJsonLogger


class GracefulShutdownController:
    """Context manager installing SIGTERM/SIGINT handlers for clean SQLite checkpoint exit.

    When a termination signal arrives, flips an internal `threading.Event` instead of aborting
    mid-transaction so the trading runner finishes its current atomic Decision Bar commit,
    closes open streams/transports, executes `SQLiteAuditLedger.checkpoint()`, and exits cleanly.
    """

    def __init__(
        self,
        *,
        logger: StructuredJsonLogger | None = None,
        install_signals: bool = True,
    ) -> None:
        self._logger = logger
        self._install_signals = install_signals
        self._stop_event = threading.Event()
        self._signal_name: str | None = None
        self._previous_handlers: dict[int, Any] = {}
        self._installed: bool = False

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    @property
    def signal_name(self) -> str | None:
        return self._signal_name

    def is_stop_requested(self) -> bool:
        """Callable predicate compatible with `run_dry_run(..., stop_requested=...)`."""
        return self._stop_event.is_set()

    def request_stop(self, reason: str = "manual") -> None:
        """Programmatically request a graceful shutdown."""
        if self._signal_name is None:
            self._signal_name = reason
        self._stop_event.set()
        if self._logger is not None:
            self._logger.info("shutdown_requested", reason=reason)

    def wait(self, timeout_seconds: float) -> bool:
        """Wait up to `timeout_seconds`, returning True immediately if shutdown is requested."""
        return self._stop_event.wait(timeout=max(0.0, float(timeout_seconds)))

    def _handle_signal(self, signum: int, frame: FrameType | None) -> None:
        del frame
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"SIG{signum}"
        self.request_stop(name)

    def install(self) -> None:
        """Install SIGINT and SIGTERM handlers when running on the main thread."""
        if not self._install_signals or self._installed:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        candidate_signals: list[int] = [signal.SIGINT]
        for sig_name in ("SIGTERM", "SIGBREAK"):
            sig_val = getattr(signal, sig_name, None)
            if isinstance(sig_val, int):
                candidate_signals.append(sig_val)
        for sig in candidate_signals:
            try:
                self._previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (OSError, ValueError):
                continue
        self._installed = True

    def restore(self) -> None:
        """Restore previously registered OS signal handlers."""
        if not self._installed:
            return
        for sig, prev in self._previous_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                continue
        self._previous_handlers.clear()
        self._installed = False

    def __enter__(self) -> GracefulShutdownController:
        self.install()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.restore()
