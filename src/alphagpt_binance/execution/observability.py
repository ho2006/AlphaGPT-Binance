"""Pure-CPU structured JSON logging and pluggable HTTP Webhook notifications."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal, TextIO, get_args
from urllib.parse import urlsplit

from alphagpt_binance.execution.broker import AccountSnapshot, PositionSnapshot
from alphagpt_binance.execution.ledger import RuntimeMode
from alphagpt_binance.portfolio.construction import BarAttribution
from alphagpt_binance.runtime.clock import Clock
from alphagpt_binance.runtime.http import HttpRequest, HttpTransport

LogLevel = Literal["INFO", "WARNING", "ERROR", "CRITICAL"]
WebhookProvider = Literal["telegram", "feishu", "dingtalk", "discord", "generic"]
AlertSeverity = Literal["info", "warning", "critical"]

WEBHOOK_PROVIDERS: tuple[str, ...] = tuple(get_args(WebhookProvider))

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api_secret",
    "secret",
    "signature",
    "authorization",
    "password",
    "passwd",
    "private_key",
    "access_token",
    "listen_key",
    "listenkey",
    "token",
)

_URL_SECRET_QUERY_RE = re.compile(
    r"([?&](?:signature|access_token|token|api_key|apikey|secret|key)=)([^&#\s]+)",
    re.IGNORECASE,
)
_TELEGRAM_BOT_TOKEN_RE = re.compile(r"(/bot)([^/\s]+)(/)", re.IGNORECASE)
_WEBHOOK_PATH_TOKEN_RE = re.compile(
    r"(/(?:webhooks|hook|robot/send)/)([^\s?]+)",
    re.IGNORECASE,
)


def _format_utc_ms(epoch_ms: int) -> str:
    if epoch_ms <= 0:
        return "none"
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=UTC).isoformat().replace("+00:00", "Z")


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS)


def redact_url(url: str) -> str:
    """Redact credentials, signatures, and embedded bot/webhook tokens from a URL string."""
    redacted = _URL_SECRET_QUERY_RE.sub(r"\1[REDACTED]", url)
    redacted = _TELEGRAM_BOT_TOKEN_RE.sub(r"\1[REDACTED]\3", redacted)
    redacted = _WEBHOOK_PATH_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    return redacted


def _sanitize_string(value: str) -> str:
    if "://" in value or "signature=" in value.lower() or "token=" in value.lower():
        return redact_url(value)
    return value


def redact_sensitive_data(value: Any, *, key_name: str = "") -> Any:
    """Recursively sanitize structured payloads so secrets never leak into logs or alerts."""
    if key_name and _is_sensitive_key(key_name):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {str(k): redact_sensitive_data(v, key_name=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int)):
        return value
    return _sanitize_string(str(value))


class StructuredJsonLogger:
    """Pure-stdlib structured JSON-line logger using the injected UTC Clock seam."""

    def __init__(
        self,
        *,
        clock: Clock,
        mode: RuntimeMode,
        stream: TextIO | None = None,
    ) -> None:
        self._clock = clock
        self._mode = mode
        self._stream = stream if stream is not None else sys.stderr

    @property
    def mode(self) -> RuntimeMode:
        return self._mode

    def log(self, level: LogLevel, event: str, **fields: Any) -> None:
        """Emit one UTC ISO-8601 JSON line with all sensitive fields redacted."""
        time_utc = self._clock.now_utc().isoformat().replace("+00:00", "Z")
        payload = {
            "time_utc": time_utc,
            "level": level,
            "event": event,
            "mode": self._mode,
            "fields": redact_sensitive_data(fields),
        }
        try:
            line = json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str)
            self._stream.write(line + "\n")
            self._stream.flush()
        except Exception:
            # Structured logging must never crash or stall the trading loop.
            return

    def info(self, event: str, **fields: Any) -> None:
        self.log("INFO", event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self.log("WARNING", event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.log("ERROR", event, **fields)

    def critical(self, event: str, **fields: Any) -> None:
        self.log("CRITICAL", event, **fields)


@dataclass(frozen=True, slots=True)
class WebhookConfig:
    """Configuration for outbound HTTP Webhook notifications."""

    provider: WebhookProvider
    url: str
    chat_id: str | None = None
    timeout_seconds: float = 10.0
    headers: Mapping[str, str] = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.provider not in WEBHOOK_PROVIDERS:
            raise ValueError(
                f"Unsupported webhook provider {self.provider!r}; "
                f"expected one of {WEBHOOK_PROVIDERS}"
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("WebhookConfig.timeout_seconds must be finite and > 0")
        if self.enabled:
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("WebhookConfig.url must use http:// or https:// with a host")
            if self.provider == "telegram" and (
                self.chat_id is None or not str(self.chat_id).strip()
            ):
                raise ValueError("WebhookConfig.chat_id is required when provider='telegram'")
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


@dataclass(frozen=True, slots=True)
class NotificationMessage:
    """Provider-agnostic operational notification message."""

    event: str
    severity: AlertSeverity
    mode: RuntimeMode
    title: str
    summary: str
    timestamp_utc: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))


@dataclass(frozen=True, slots=True)
class WebhookDeliveryResult:
    """Fault-isolated outcome of one outbound Webhook notification attempt."""

    delivered: bool
    provider: WebhookProvider
    event: str
    status_code: int | None
    error: str | None = None


def _render_plain_text(message: NotificationMessage, *, max_chars: int = 3800) -> str:
    tag = message.severity.upper()
    body = (
        f"[{tag}] [{message.mode}] {message.title}\n{message.summary}\nUTC: {message.timestamp_utc}"
    )
    if len(body) > max_chars:
        return body[: max_chars - 3] + "..."
    return body


def format_webhook_payload(
    provider: WebhookProvider,
    message: NotificationMessage,
    *,
    chat_id: str | None = None,
) -> dict[str, Any]:
    """Build a provider JSON payload for Telegram, Feishu, DingTalk, Discord, or generic."""
    if provider == "telegram":
        return {
            "chat_id": str(chat_id or ""),
            "text": _render_plain_text(message, max_chars=4000),
        }
    if provider == "feishu":
        return {
            "msg_type": "text",
            "content": {"text": _render_plain_text(message, max_chars=3800)},
        }
    if provider == "dingtalk":
        return {
            "msgtype": "text",
            "text": {"content": _render_plain_text(message, max_chars=3800)},
        }
    if provider == "discord":
        return {
            "content": _render_plain_text(message, max_chars=2000),
        }
    return {
        "event": message.event,
        "severity": message.severity,
        "mode": message.mode,
        "title": message.title,
        "summary": message.summary,
        "timestamp_utc": message.timestamp_utc,
        "fields": redact_sensitive_data(message.fields),
    }


def _summarize_attribution(attribution: BarAttribution | None) -> dict[str, dict[str, float]]:
    if attribution is None:
        return {}
    summary: dict[str, dict[str, float]] = {}
    for fname in sorted(attribution.factor_names):
        emap = attribution.factor_exposure_contributions.get(fname, {})
        summary[fname] = {
            "gross_exposure": float(sum(abs(v) for v in emap.values())),
            "net_exposure": float(sum(emap.values())),
        }
    return summary


class WebhookNotifier:
    """Fault-isolated pluggable HTTP Webhook notifier built strictly on the HttpTransport seam."""

    def __init__(
        self,
        *,
        http: HttpTransport,
        clock: Clock,
        config: WebhookConfig,
        logger: StructuredJsonLogger | None = None,
    ) -> None:
        self._http = http
        self._clock = clock
        self._config = config
        self._logger = logger

    @property
    def config(self) -> WebhookConfig:
        return self._config

    def _now_utc_iso(self) -> str:
        return self._clock.now_utc().isoformat().replace("+00:00", "Z")

    def send(self, message: NotificationMessage) -> WebhookDeliveryResult:
        """Dispatch a NotificationMessage without ever raising into the trading loop."""
        if not self._config.enabled:
            return WebhookDeliveryResult(
                delivered=False,
                provider=self._config.provider,
                event=message.event,
                status_code=None,
                error="webhook disabled",
            )

        try:
            payload = format_webhook_payload(
                self._config.provider,
                message,
                chat_id=self._config.chat_id,
            )
            body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
            headers = {"Content-Type": "application/json", **dict(self._config.headers)}
            request = HttpRequest(
                method="POST",
                url=self._config.url,
                headers=headers,
                body=body,
                timeout_seconds=self._config.timeout_seconds,
            )
            response = self._http.send(request)
            if response.status_code >= 400:
                preview = response.body[:160].decode("utf-8", errors="replace").strip()
                err_msg = (
                    f"HTTP {response.status_code}: {preview}"
                    if preview
                    else f"HTTP {response.status_code}"
                )
                if self._logger is not None:
                    self._logger.warning(
                        "webhook_delivery_failed",
                        provider=self._config.provider,
                        webhook_event=message.event,
                        status_code=response.status_code,
                        url=redact_url(self._config.url),
                        error=err_msg,
                    )
                return WebhookDeliveryResult(
                    delivered=False,
                    provider=self._config.provider,
                    event=message.event,
                    status_code=response.status_code,
                    error=err_msg,
                )
            return WebhookDeliveryResult(
                delivered=True,
                provider=self._config.provider,
                event=message.event,
                status_code=response.status_code,
                error=None,
            )
        except Exception as exc:
            err_msg = redact_url(str(exc))
            if self._logger is not None:
                self._logger.warning(
                    "webhook_delivery_failed",
                    provider=self._config.provider,
                    webhook_event=message.event,
                    status_code=None,
                    url=redact_url(self._config.url),
                    error=err_msg,
                )
            return WebhookDeliveryResult(
                delivered=False,
                provider=self._config.provider,
                event=message.event,
                status_code=None,
                error=err_msg,
            )

    def notify_rebalance_summary(
        self,
        *,
        mode: RuntimeMode,
        portfolio_name: str,
        decision_bar_ms: int,
        account: AccountSnapshot,
        positions: Mapping[str, PositionSnapshot],
        fill_count: int,
        bar_funding_pnl: float,
        attribution: BarAttribution | None = None,
    ) -> WebhookDeliveryResult:
        """Send a concise per-rebalance equity, positions, and Factor attribution summary."""
        attr_summary = _summarize_attribution(attribution)
        top_positions = sorted(
            positions.values(),
            key=lambda p: abs(p.notional),
            reverse=True,
        )[:6]
        pos_text = (
            ", ".join(
                f"{p.symbol} {p.notional / account.equity:+.2f}x"
                if account.equity > 0.0
                else f"{p.symbol} {p.quantity:+.4f}"
                for p in top_positions
            )
            if top_positions
            else "flat"
        )
        attr_text = (
            ", ".join(
                f"{fname}({vals['gross_exposure']:.2f}x/{vals['net_exposure']:+.2f}x)"
                for fname, vals in attr_summary.items()
            )
            if attr_summary
            else "none"
        )
        bar_utc = _format_utc_ms(decision_bar_ms)
        summary = (
            f"Factor Portfolio: {portfolio_name} | Decision Bar: {bar_utc}\n"
            f"Equity: {account.equity:,.2f} USDT | DD: {account.drawdown * 100.0:.2f}% | "
            f"Gross Leverage: {account.gross_leverage:.2f}x | "
            f"Net Exposure: {account.net_exposure:+.2f}x\n"
            f"Fills: {fill_count} | Funding Settlement: {bar_funding_pnl:+,.4f} USDT | "
            f"Open Positions ({len(positions)}): {pos_text}\n"
            f"Factor Attribution: {attr_text}"
        )
        message = NotificationMessage(
            event="rebalance_summary",
            severity="info",
            mode=mode,
            title=f"Rebalance Summary ({portfolio_name})",
            summary=summary,
            timestamp_utc=self._now_utc_iso(),
            fields={
                "portfolio_name": portfolio_name,
                "decision_bar_ms": decision_bar_ms,
                "equity": account.equity,
                "wallet_balance": account.wallet_balance,
                "drawdown": account.drawdown,
                "gross_leverage": account.gross_leverage,
                "net_exposure": account.net_exposure,
                "fill_count": fill_count,
                "bar_funding_pnl": bar_funding_pnl,
                "open_position_count": len(positions),
                "positions": {
                    sym: {
                        "quantity": pos.quantity,
                        "notional": pos.notional,
                        "unrealized_pnl": pos.unrealized_pnl,
                    }
                    for sym, pos in sorted(positions.items())
                },
                "factor_attribution": attr_summary,
            },
        )
        return self.send(message)

    def notify_drawdown_brake(
        self,
        *,
        mode: RuntimeMode,
        portfolio_name: str,
        decision_bar_ms: int,
        account: AccountSnapshot,
        drawdown_half_threshold: float,
        drawdown_scale: float,
    ) -> WebhookDeliveryResult:
        """Send an urgent warning when the Risk Envelope drawdown brake halves exposure."""
        bar_utc = _format_utc_ms(decision_bar_ms)
        dd_pct = account.drawdown * 100.0
        half_pct = drawdown_half_threshold * 100.0
        summary = (
            f"Factor Portfolio: {portfolio_name} | Decision Bar: {bar_utc}\n"
            f"Drawdown: {dd_pct:.2f}% >= {half_pct:.1f}% brake\n"
            f"Equity: {account.equity:,.2f} USDT (Peak: {account.peak_equity:,.2f}) | "
            f"Risk Envelope drawdown scale: {drawdown_scale:.2f}x"
        )
        message = NotificationMessage(
            event="drawdown_brake_active",
            severity="warning",
            mode=mode,
            title=f"Risk Envelope Drawdown Brake ({portfolio_name})",
            summary=summary,
            timestamp_utc=self._now_utc_iso(),
            fields={
                "portfolio_name": portfolio_name,
                "decision_bar_ms": decision_bar_ms,
                "equity": account.equity,
                "peak_equity": account.peak_equity,
                "drawdown": account.drawdown,
                "drawdown_half_threshold": drawdown_half_threshold,
                "drawdown_scale": drawdown_scale,
            },
        )
        return self.send(message)

    def notify_kill_switch(
        self,
        *,
        mode: RuntimeMode,
        portfolio_name: str,
        reason: str,
        triggered_at_ms: int,
        flattened: bool,
        flatten_fill_count: int,
        details: Mapping[str, Any] | None = None,
    ) -> WebhookDeliveryResult:
        """Send an urgent critical alert when the Kill-Switch activates and latches."""
        safe_details = redact_sensitive_data(dict(details or {}))
        action = (
            f"force_flatten executed ({flatten_fill_count} fills)"
            if flattened
            else "new opening orders halted (positions retained per config)"
        )
        summary = (
            f"Factor Portfolio: {portfolio_name} | Kill-Switch ACTIVE\n"
            f"Reason: {reason} | Triggered: {_format_utc_ms(triggered_at_ms)}\n"
            f"Protection: {action}\n"
            f"Details: {json.dumps(safe_details, sort_keys=True, default=str)}"
        )
        message = NotificationMessage(
            event="kill_switch_triggered",
            severity="critical",
            mode=mode,
            title=f"Kill-Switch Activated ({reason})",
            summary=summary,
            timestamp_utc=self._now_utc_iso(),
            fields={
                "portfolio_name": portfolio_name,
                "reason": reason,
                "triggered_at_ms": triggered_at_ms,
                "flattened": flattened,
                "flatten_fill_count": flatten_fill_count,
                "details": safe_details,
            },
        )
        return self.send(message)

    def notify_runtime_exception(
        self,
        *,
        mode: RuntimeMode,
        portfolio_name: str,
        error_type: str,
        error_message: str,
        decision_bar_ms: int | None = None,
    ) -> WebhookDeliveryResult:
        """Send an urgent alert when an unhandled runtime exception interrupts execution."""
        safe_error = redact_url(error_message)
        bar_line = (
            f" | Decision Bar: {_format_utc_ms(decision_bar_ms)}"
            if decision_bar_ms is not None and decision_bar_ms > 0
            else ""
        )
        summary = (
            f"Factor Portfolio: {portfolio_name}{bar_line}\nException: {error_type}: {safe_error}"
        )
        message = NotificationMessage(
            event="runtime_exception",
            severity="critical",
            mode=mode,
            title=f"Runtime Exception ({error_type})",
            summary=summary,
            timestamp_utc=self._now_utc_iso(),
            fields={
                "portfolio_name": portfolio_name,
                "decision_bar_ms": decision_bar_ms,
                "error_type": error_type,
                "error_message": safe_error,
            },
        )
        return self.send(message)

    def notify_alert(
        self,
        *,
        mode: RuntimeMode,
        event: str,
        severity: AlertSeverity,
        title: str,
        summary: str,
        fields: Mapping[str, Any] | None = None,
    ) -> WebhookDeliveryResult:
        """Send a generic urgent alert (reusable by Canary Mode / Live Mode preflight & guards)."""
        message = NotificationMessage(
            event=event,
            severity=severity,
            mode=mode,
            title=title,
            summary=redact_url(summary),
            timestamp_utc=self._now_utc_iso(),
            fields=redact_sensitive_data(dict(fields or {})),
        )
        return self.send(message)
