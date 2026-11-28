"""Pure-CPU historical replay runner, performance metrics, and auditable report export."""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from alphagpt_binance.data.models import DAY_MS, HOUR_MS, ContractSpec, DataError, MarginBracket
from alphagpt_binance.data.store import (
    ParquetMarketStore,
    commit_pending_files,
    rollback_pending_files,
    write_temp_json,
    write_temp_parquet,
)
from alphagpt_binance.data.universe import UniverseConfig, UniverseResult, build_dynamic_universe
from alphagpt_binance.execution.backtest_broker import BacktestBroker, BacktestBrokerConfig
from alphagpt_binance.execution.broker import (
    AccountSnapshot,
    BarMarketState,
    CostModelConfig,
    ExecutionError,
    FillRecord,
    FundingEvent,
    FundingSettlementInput,
    LiquidationEvent,
    ReconciliationReport,
)
from alphagpt_binance.factors import (
    FactorNode,
    FieldNode,
    OpNode,
    evaluate_factor_catalog,
    load_factor_panel,
)
from alphagpt_binance.portfolio import (
    BarAttribution,
    FactorPortfolioConfig,
    FactorPortfolioEngine,
    compute_causal_macro_offset,
    compute_lagged_annual_volatility,
)
from alphagpt_binance.runtime.clock import ensure_utc, to_utc_ms

_REQUIRED_EXECUTION_FIELDS: tuple[str, ...] = (
    "close",
    "high",
    "low",
    "quote_volume",
    "mark_close",
    "mark_high",
    "mark_low",
)

EQUITY_CURVE_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("wallet_balance", pa.float64()),
        ("unrealized_pnl", pa.float64()),
        ("equity", pa.float64()),
        ("peak_equity", pa.float64()),
        ("drawdown", pa.float64()),
        ("gross_leverage", pa.float64()),
        ("net_exposure", pa.float64()),
        ("vol_scale", pa.float64()),
        ("drawdown_scale", pa.float64()),
        ("kill_switch_triggered", pa.bool_()),
        ("liquidated", pa.bool_()),
        ("rebalanced", pa.bool_()),
        ("bar_fees", pa.float64()),
        ("bar_slippage_cost", pa.float64()),
        ("bar_funding_pnl", pa.float64()),
        ("bar_turnover", pa.float64()),
        ("fill_count", pa.int32()),
    ]
)

ATTRIBUTION_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("decision_bar_utc", pa.string()),
        ("symbol", pa.string()),
        ("factor_name", pa.string()),
        ("score_contribution", pa.float64()),
        ("exposure_contribution", pa.float64()),
        ("composite_score", pa.float64()),
        ("target_exposure", pa.float64()),
        ("macro_offset_exposure", pa.float64()),
    ]
)

FILLS_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("symbol", pa.string()),
        ("side", pa.string()),
        ("quantity", pa.float64()),
        ("signed_quantity", pa.float64()),
        ("reference_price", pa.float64()),
        ("execution_price", pa.float64()),
        ("notional", pa.float64()),
        ("fee", pa.float64()),
        ("slippage_cost", pa.float64()),
        ("realized_pnl", pa.float64()),
        ("reduce_only", pa.bool_()),
        ("reason", pa.string()),
    ]
)

FUNDING_EVENTS_SCHEMA: pa.Schema = pa.schema(
    [
        ("decision_bar_ms", pa.int64()),
        ("funding_time_ms", pa.int64()),
        ("symbol", pa.string()),
        ("position_quantity", pa.float64()),
        ("mark_price", pa.float64()),
        ("notional", pa.float64()),
        ("funding_rate", pa.float64()),
        ("funding_interval_hours", pa.int32()),
        ("cash_flow", pa.float64()),
    ]
)


def _format_utc_ms(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000, tz=UTC).isoformat().replace("+00:00", "Z")


def _collect_ast_fields(node: FactorNode, out: set[str]) -> None:
    if isinstance(node, FieldNode):
        out.add(node.name)
    elif isinstance(node, OpNode):
        for arg in node.args:
            _collect_ast_fields(arg, out)


def _write_temp_text(content: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{uuid.uuid4().hex}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _load_specs_from_store(
    store: ParquetMarketStore,
    symbols: tuple[str, ...],
) -> dict[str, ContractSpec]:
    df = store.read_contracts(latest_only=True)
    specs: dict[str, ContractSpec] = {}
    if not df.empty:
        for row in df.itertuples(index=False):
            sym = str(row.symbol).upper()
            onboard = None if pd.isna(row.onboard_date_ms) else int(row.onboard_date_ms)
            delivery = None if pd.isna(row.delivery_date_ms) else int(row.delivery_date_ms)
            specs[sym] = ContractSpec(
                symbol=sym,
                pair=str(row.pair),
                contract_type=str(row.contract_type),
                status=str(row.status),
                base_asset=str(row.base_asset),
                quote_asset=str(row.quote_asset),
                margin_asset=str(row.margin_asset),
                onboard_date_ms=onboard,
                delivery_date_ms=delivery,
                price_precision=int(row.price_precision),
                quantity_precision=int(row.quantity_precision),
                tick_size=float(row.tick_size),
                step_size=float(row.step_size),
                min_qty=float(row.min_qty),
                min_notional=float(row.min_notional),
                maint_margin_percent=float(row.maint_margin_percent),
                required_margin_percent=float(row.required_margin_percent),
                funding_interval_hours=int(row.funding_interval_hours),
                metadata_source=str(row.metadata_source),
                synced_at_ms=int(row.synced_at_ms),
            )
    missing = [sym for sym in symbols if sym not in specs]
    if missing:
        raise ExecutionError(
            f"Missing ContractSpec metadata in store {store.root_dir} for contract(s): {missing}"
        )
    return {sym: specs[sym] for sym in symbols}


def _load_brackets_from_store(
    store: ParquetMarketStore,
    symbols: tuple[str, ...],
) -> dict[str, tuple[MarginBracket, ...]]:
    df = store.read_margin_brackets(latest_only=True)
    grouped: dict[str, list[MarginBracket]] = {}
    sym_set = set(symbols)
    if not df.empty:
        for row in df.itertuples(index=False):
            sym = str(row.symbol).upper()
            if sym not in sym_set:
                continue
            grouped.setdefault(sym, []).append(
                MarginBracket(
                    symbol=sym,
                    bracket=int(row.bracket),
                    initial_leverage=int(row.initial_leverage),
                    notional_floor=float(row.notional_floor),
                    notional_cap=float(row.notional_cap),
                    maint_margin_ratio=float(row.maint_margin_ratio),
                    cum=float(row.cum),
                    bracket_source=str(row.bracket_source),
                    synced_at_ms=int(row.synced_at_ms),
                )
            )
    return {
        sym: tuple(sorted(items, key=lambda b: (b.notional_floor, b.bracket)))
        for sym, items in grouped.items()
    }


def _load_funding_schedule(
    store: ParquetMarketStore,
    symbols: tuple[str, ...],
    decision_bars_ms: npt.NDArray[np.int64],
) -> dict[int, list[FundingSettlementInput]]:
    """Bucket committed Funding Settlement rows to the Decision Bar index `(prev, curr]`."""
    schedule: dict[int, list[FundingSettlementInput]] = {}
    if decision_bars_ms.size == 0:
        return schedule
    min_ms = int(decision_bars_ms[0])
    max_ms = int(decision_bars_ms[-1])
    for sym in symbols:
        df = store.read_funding_rates(sym, start_ms=min_ms, end_ms=max_ms)
        if df.empty:
            continue
        f_times = df["funding_time_ms"].to_numpy(dtype=np.int64, copy=False)
        f_rates = df["funding_rate"].to_numpy(dtype=np.float64, copy=False)
        f_intervals = df["funding_interval_hours"].to_numpy(dtype=np.int32, copy=False)
        positions = np.searchsorted(decision_bars_ms, f_times, side="left")
        for idx in range(len(f_times)):
            pos = int(positions[idx])
            if pos <= 0 or pos >= decision_bars_ms.size:
                continue
            bar_ms = int(decision_bars_ms[pos])
            prev_ms = int(decision_bars_ms[pos - 1])
            ft = int(f_times[idx])
            if prev_ms < ft <= bar_ms:
                schedule.setdefault(pos, []).append(
                    FundingSettlementInput(
                        funding_time_ms=ft,
                        symbol=sym,
                        funding_rate=float(f_rates[idx]),
                        funding_interval_hours=int(f_intervals[idx]),
                    )
                )
    return schedule


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Configuration for standalone pure-CPU BacktestBroker historical replay."""

    initial_equity: float = 10_000.0
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)
    universe_config: UniverseConfig = field(default_factory=UniverseConfig)
    use_dynamic_universe: bool = True
    start_utc: datetime | None = None
    end_utc: datetime | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_equity) or self.initial_equity <= 0.0:
            raise ValueError(f"initial_equity must be finite and > 0, got {self.initial_equity!r}")
        if self.start_utc is not None:
            object.__setattr__(self, "start_utc", ensure_utc(self.start_utc))
        if self.end_utc is not None:
            object.__setattr__(self, "end_utc", ensure_utc(self.end_utc))
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.start_utc > self.end_utc
        ):
            raise ValueError("start_utc must not exceed end_utc")


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Compounded performance, risk, liquidation, turnover, and cost summary."""

    start_utc: str
    end_utc: str
    decision_bar_count: int
    rebalance_count: int
    initial_equity: float
    final_equity: float
    total_return: float
    cagr: float
    daily_sharpe: float
    calmar: float
    max_drawdown: float
    annualized_volatility: float
    liquidation_count: int
    kill_switch_triggered: bool
    total_turnover: float
    annualized_turnover: float
    total_fills: int
    total_fees: float
    total_slippage_cost: float
    total_funding_pnl: float
    total_realized_pnl: float
    total_costs: float
    mean_gross_leverage: float
    max_gross_leverage: float
    mean_abs_net_exposure: float
    max_abs_net_exposure: float


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Complete auditable output of a BacktestBroker historical replay run."""

    portfolio_name: str
    metrics: BacktestMetrics
    equity_curve: pd.DataFrame
    attribution_frame: pd.DataFrame
    fills: tuple[FillRecord, ...]
    funding_events: tuple[FundingEvent, ...]
    liquidation_events: tuple[LiquidationEvent, ...]
    reconciliation: ReconciliationReport

    def to_report_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of metrics and reconciliation state."""
        return {
            "portfolio_name": self.portfolio_name,
            "metrics": asdict(self.metrics),
            "reconciliation": {
                "decision_bar_ms": self.reconciliation.decision_bar_ms,
                "in_sync": self.reconciliation.in_sync,
                "equity_discrepancy": self.reconciliation.equity_discrepancy,
                "position_discrepancies": dict(self.reconciliation.position_discrepancies),
                "notes": list(self.reconciliation.notes),
            },
        }

    def format_text_report(self) -> str:
        """Render a concise plain-text historical replay metrics and cost digest."""
        m = self.metrics
        lines = [
            (
                f"Factor Portfolio: {self.portfolio_name} "
                f"[{m.start_utc} .. {m.end_utc}] "
                f"(Decision Bars={m.decision_bar_count}, rebalances={m.rebalance_count})"
            ),
            (
                f"Equity: {m.initial_equity:,.2f} -> {m.final_equity:,.2f} USDT | "
                f"Total Return: {m.total_return:.2%} | CAGR: {m.cagr:.2%}"
            ),
            (
                f"Daily Sharpe: {m.daily_sharpe:.3f} | Calmar: {m.calmar:.3f} | "
                f"Max Drawdown: {m.max_drawdown:.2%} | "
                f"Annualized Vol: {m.annualized_volatility:.2%}"
            ),
            (
                f"Liquidations: {m.liquidation_count} | "
                f"Kill-Switch: {'TRIGGERED' if m.kill_switch_triggered else 'clear'} | "
                f"Gross Leverage (mean/max): "
                f"{m.mean_gross_leverage:.2f}x/{m.max_gross_leverage:.2f}x | "
                f"Abs Net Exposure (mean/max): "
                f"{m.mean_abs_net_exposure:.3f}/{m.max_abs_net_exposure:.3f}"
            ),
            (
                f"Turnover (total/ann.): {m.total_turnover:.2f}x/{m.annualized_turnover:.2f}x | "
                f"Fills: {m.total_fills} | Fees: {m.total_fees:,.2f} USDT | "
                f"Slippage: {m.total_slippage_cost:,.2f} USDT | "
                f"Funding Settlement PnL: {m.total_funding_pnl:+,.2f} USDT"
            ),
        ]
        return "\n".join(lines) + "\n"

    def format_markdown_report(self) -> str:
        """Render an auditable Markdown report summarizing replay performance and costs."""
        m = self.metrics
        rows = [
            ("Period (UTC)", f"`{m.start_utc}` .. `{m.end_utc}`"),
            ("Decision Bars / Rebalances", f"{m.decision_bar_count} / {m.rebalance_count}"),
            ("Initial / Final Equity (USDT)", f"{m.initial_equity:,.2f} / {m.final_equity:,.2f}"),
            ("Total Compounded Return", f"{m.total_return:.2%}"),
            ("CAGR", f"{m.cagr:.2%}"),
            ("Daily Sharpe", f"{m.daily_sharpe:.3f}"),
            ("Calmar Ratio", f"{m.calmar:.3f}"),
            ("Max Drawdown", f"{m.max_drawdown:.2%}"),
            ("Annualized Volatility", f"{m.annualized_volatility:.2%}"),
            ("Liquidations", f"{m.liquidation_count}"),
            ("Kill-Switch", "TRIGGERED" if m.kill_switch_triggered else "clear"),
            (
                "Total / Annualized Turnover",
                f"{m.total_turnover:.2f}x / {m.annualized_turnover:.2f}x",
            ),
            ("Total Fills", f"{m.total_fills}"),
            ("Taker Fees (USDT)", f"{m.total_fees:,.4f}"),
            ("Dynamic Slippage Cost (USDT)", f"{m.total_slippage_cost:,.4f}"),
            ("Total Execution Costs (USDT)", f"{m.total_costs:,.4f}"),
            ("Funding Settlement PnL (USDT)", f"{m.total_funding_pnl:+,.4f}"),
            (
                "Gross Leverage (mean / max)",
                f"{m.mean_gross_leverage:.3f}x / {m.max_gross_leverage:.3f}x",
            ),
            (
                "Abs Net Exposure (mean / max)",
                f"{m.mean_abs_net_exposure:.4f} / {m.max_abs_net_exposure:.4f}",
            ),
            ("Ledger Reconciliation", "in_sync" if self.reconciliation.in_sync else "MISMATCH"),
        ]
        lines = [
            f"# Historical Replay Report: `{self.portfolio_name}`",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            *(f"| {label} | {value} |" for label, value in rows),
            "",
        ]
        return "\n".join(lines)

    def export(self, output_dir: Path | str) -> dict[str, Path]:
        """Atomically export JSON metrics, Markdown report, and Parquet replay tables."""
        return export_backtest_result(self, output_dir)


def _fills_frame(fills: tuple[FillRecord, ...]) -> pd.DataFrame:
    if not fills:
        return pa.Table.from_pylist([], schema=FILLS_SCHEMA).to_pandas()
    return pd.DataFrame([asdict(item) for item in fills])


def _funding_events_frame(events: tuple[FundingEvent, ...]) -> pd.DataFrame:
    if not events:
        return pa.Table.from_pylist([], schema=FUNDING_EVENTS_SCHEMA).to_pandas()
    return pd.DataFrame([asdict(item) for item in events])


def export_backtest_result(result: BacktestResult, output_dir: Path | str) -> dict[str, Path]:
    """Atomically write metrics JSON, Markdown report, equity, attribution, fills, and funding."""
    root = Path(output_dir)
    targets = {
        "metrics": root / "metrics.json",
        "report": root / "report.md",
        "equity_curve": root / "equity_curve.parquet",
        "attribution": root / "attribution.parquet",
        "fills": root / "fills.parquet",
        "funding_events": root / "funding_events.parquet",
    }
    pending: list[tuple[Path, Path]] = []
    try:
        parquet_jobs: tuple[tuple[str, pd.DataFrame, pa.Schema], ...] = (
            ("equity_curve", result.equity_curve, EQUITY_CURVE_SCHEMA),
            ("attribution", result.attribution_frame, ATTRIBUTION_SCHEMA),
            ("fills", _fills_frame(result.fills), FILLS_SCHEMA),
            ("funding_events", _funding_events_frame(result.funding_events), FUNDING_EVENTS_SCHEMA),
        )
        for key, frame, schema in parquet_jobs:
            target = targets[key]
            pending.append((write_temp_parquet(frame, target, schema), target))
        pending.append(
            (write_temp_json(result.to_report_dict(), targets["metrics"]), targets["metrics"])
        )
        pending.append(
            (
                _write_temp_text(result.format_markdown_report(), targets["report"]),
                targets["report"],
            )
        )
        commit_pending_files(pending)
    except Exception:
        rollback_pending_files(pending)
        raise
    return targets


def _compute_backtest_metrics(
    *,
    equity_curve: pd.DataFrame,
    initial_equity: float,
    rebalance_count: int,
    total_fills: int,
    final_snap: AccountSnapshot,
    kill_switch_triggered: bool,
) -> BacktestMetrics:
    bars_ms = equity_curve["decision_bar_ms"].to_numpy(dtype=np.int64, copy=False)
    equities = equity_curve["equity"].to_numpy(dtype=np.float64, copy=False)
    drawdowns = equity_curve["drawdown"].to_numpy(dtype=np.float64, copy=False)
    gross_levs = equity_curve["gross_leverage"].to_numpy(dtype=np.float64, copy=False)
    net_exps = equity_curve["net_exposure"].to_numpy(dtype=np.float64, copy=False)
    turnovers = equity_curve["bar_turnover"].to_numpy(dtype=np.float64, copy=False)

    start_ms = int(bars_ms[0])
    end_ms = int(bars_ms[-1])
    final_equity = float(equities[-1])
    total_return = (final_equity / initial_equity) - 1.0

    elapsed_ms = max(end_ms - start_ms, HOUR_MS)
    elapsed_years = elapsed_ms / (365.0 * DAY_MS)
    if final_equity <= 0.0:
        cagr = -1.0
    else:
        ratio = final_equity / initial_equity
        try:
            cagr = math.pow(ratio, 1.0 / elapsed_years) - 1.0
        except OverflowError:
            cagr = 0.0 if ratio <= 1.0 else 1e9
        if not math.isfinite(cagr):
            cagr = -1.0 if ratio < 1.0 else 1e9

    max_drawdown = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0
    calmar = float(cagr / max_drawdown) if max_drawdown > 1e-12 else 0.0

    # Hourly annualized volatility
    hourly_rets: list[float] = []
    for idx in range(1, equities.size):
        prev_eq = float(equities[idx - 1])
        cur_eq = float(equities[idx])
        if prev_eq > 0.0 and math.isfinite(cur_eq):
            hourly_rets.append((cur_eq / prev_eq) - 1.0)
    if len(hourly_rets) >= 2:
        ann_vol = float(np.std(np.asarray(hourly_rets, dtype=np.float64), ddof=1)) * math.sqrt(
            8760.0
        )
    else:
        ann_vol = 0.0

    # Daily Sharpe from UTC end-of-day closing equities.
    # Because `decision_bar_ms` is the bar close (`open_time_ms + HOUR_MS`),
    # `00:00Z` closes the final hour (`23:00Z..24:00Z`) of the prior UTC day.
    day_buckets = (bars_ms - 1) // DAY_MS
    daily_close_equities: list[float] = []
    for idx in range(equities.size):
        if idx == equities.size - 1 or day_buckets[idx] != day_buckets[idx + 1]:
            daily_close_equities.append(float(equities[idx]))

    daily_rets: list[float] = []
    prev_day_eq = initial_equity
    for day_eq in daily_close_equities:
        if prev_day_eq > 0.0 and math.isfinite(day_eq):
            daily_rets.append((day_eq / prev_day_eq) - 1.0)
        prev_day_eq = day_eq

    if len(daily_rets) >= 2:
        daily_arr = np.asarray(daily_rets, dtype=np.float64)
        daily_std = float(np.std(daily_arr, ddof=1))
        daily_sharpe = (
            float(np.mean(daily_arr) / daily_std * math.sqrt(365.0)) if daily_std > 1e-12 else 0.0
        )
    else:
        daily_sharpe = 0.0

    total_turnover = float(np.sum(turnovers))
    annualized_turnover = float(total_turnover / elapsed_years)

    return BacktestMetrics(
        start_utc=_format_utc_ms(start_ms),
        end_utc=_format_utc_ms(end_ms),
        decision_bar_count=int(bars_ms.size),
        rebalance_count=rebalance_count,
        initial_equity=initial_equity,
        final_equity=final_equity,
        total_return=total_return,
        cagr=cagr,
        daily_sharpe=daily_sharpe,
        calmar=calmar,
        max_drawdown=max_drawdown,
        annualized_volatility=ann_vol,
        liquidation_count=final_snap.liquidation_count,
        kill_switch_triggered=kill_switch_triggered,
        total_turnover=total_turnover,
        annualized_turnover=annualized_turnover,
        total_fills=total_fills,
        total_fees=final_snap.cumulative_fees,
        total_slippage_cost=final_snap.cumulative_slippage_cost,
        total_funding_pnl=final_snap.cumulative_funding_pnl,
        total_realized_pnl=final_snap.cumulative_realized_pnl,
        total_costs=final_snap.cumulative_fees + final_snap.cumulative_slippage_cost,
        mean_gross_leverage=float(np.mean(gross_levs)) if gross_levs.size else 0.0,
        max_gross_leverage=float(np.max(gross_levs)) if gross_levs.size else 0.0,
        mean_abs_net_exposure=float(np.mean(np.abs(net_exps))) if net_exps.size else 0.0,
        max_abs_net_exposure=float(np.max(np.abs(net_exps))) if net_exps.size else 0.0,
    )


def _append_attribution_rows(
    rows: list[dict[str, Any]],
    *,
    bar_utc: str,
    attribution: BarAttribution,
) -> None:
    for sym in attribution.symbols:
        comp = float(attribution.composite_scores[sym])
        target_exp = float(attribution.target_exposures[sym])
        macro_exp = float(attribution.macro_offset_exposures[sym])
        if not math.isfinite(comp) and abs(target_exp) <= 1e-15:
            continue
        for fname in attribution.factor_names:
            rows.append(
                {
                    "decision_bar_ms": attribution.decision_bar_ms,
                    "decision_bar_utc": bar_utc,
                    "symbol": sym,
                    "factor_name": fname,
                    "score_contribution": float(attribution.factor_score_contributions[fname][sym]),
                    "exposure_contribution": float(
                        attribution.factor_exposure_contributions[fname][sym]
                    ),
                    "composite_score": comp,
                    "target_exposure": target_exp,
                    "macro_offset_exposure": macro_exp,
                }
            )


def _build_macro_reference_series(
    *,
    symbols: tuple[str, ...],
    close_matrix: npt.NDArray[np.float64],
    universe_mask: npt.NDArray[np.bool_],
    reference_symbol: str | None,
) -> npt.NDArray[np.float64]:
    if reference_symbol is not None and reference_symbol in symbols:
        col = symbols.index(reference_symbol)
        return close_matrix[:, col].copy()

    # Fallback: causal equal-weight active Universe return index
    t_len = close_matrix.shape[0]
    index_curve = np.ones(t_len, dtype=np.float64)
    for t in range(1, t_len):
        valid = (
            universe_mask[t]
            & np.isfinite(close_matrix[t])
            & np.isfinite(close_matrix[t - 1])
            & (close_matrix[t - 1] > 0.0)
        )
        if bool(np.any(valid)):
            avg_ret = float(np.mean(close_matrix[t, valid] / close_matrix[t - 1, valid] - 1.0))
            index_curve[t] = index_curve[t - 1] * max(1e-6, 1.0 + avg_ret)
        else:
            index_curve[t] = index_curve[t - 1]
    return index_curve


def run_backtest(
    store: ParquetMarketStore,
    portfolio_config: FactorPortfolioConfig,
    backtest_config: BacktestConfig | None = None,
    *,
    universe: UniverseResult | None = None,
) -> BacktestResult:
    """Run an end-to-end pure-CPU BacktestBroker replay for a locked Factor Portfolio."""
    cfg = backtest_config if backtest_config is not None else BacktestConfig()

    resolved_universe: UniverseResult | None = universe
    if resolved_universe is None and cfg.use_dynamic_universe:
        resolved_universe = build_dynamic_universe(
            store,
            cfg.universe_config,
            start_utc=cfg.start_utc,
            end_utc=cfg.end_utc,
        )

    needed_fields: set[str] = set(_REQUIRED_EXECUTION_FIELDS)
    for fw in portfolio_config.factors:
        _collect_ast_fields(fw.factor.expr, needed_fields)

    start_ms = to_utc_ms(cfg.start_utc) if cfg.start_utc is not None else None
    end_ms = to_utc_ms(cfg.end_utc) if cfg.end_utc is not None else None

    panel = load_factor_panel(
        store,
        universe=resolved_universe,
        fields=tuple(sorted(needed_fields)),
        start_decision_bar_ms=start_ms,
        end_decision_bar_ms=end_ms,
    )
    if panel.decision_bars_ms.size == 0:
        raise DataError("Loaded FactorPanel has zero Decision Bars")

    factor_outputs = evaluate_factor_catalog(portfolio_config.factor_specs, panel)
    specs = _load_specs_from_store(store, panel.symbols)
    brackets = _load_brackets_from_store(store, panel.symbols)
    funding_schedule = _load_funding_schedule(store, panel.symbols, panel.decision_bars_ms)

    force_flatten_matrix: npt.NDArray[np.bool_]
    if resolved_universe is not None:
        ff_df = resolved_universe.force_flatten_mask.reindex(
            index=panel.decision_bars_ms,
            columns=list(panel.symbols),
            fill_value=False,
        )
        force_flatten_matrix = ff_df.to_numpy(dtype=bool, copy=True)
    else:
        force_flatten_matrix = np.zeros(panel.shape, dtype=bool)

    broker = BacktestBroker(
        specs=specs,
        brackets=brackets,
        config=BacktestBrokerConfig(
            initial_equity=cfg.initial_equity,
            cost_model=cfg.cost_model,
        ),
    )
    engine = FactorPortfolioEngine(portfolio_config)
    risk = portfolio_config.risk_envelope

    close_mat = panel.get_field("close")
    high_mat = panel.get_field("high")
    low_mat = panel.get_field("low")
    qvol_mat = panel.get_field("quote_volume")
    mark_close_mat = panel.get_field("mark_close")
    mark_high_mat = panel.get_field("mark_high")
    mark_low_mat = panel.get_field("mark_low")

    macro_ref_series = _build_macro_reference_series(
        symbols=panel.symbols,
        close_matrix=close_mat,
        universe_mask=panel.universe_mask,
        reference_symbol=risk.macro_offset.reference_symbol,
    )

    equity_rows: list[dict[str, Any]] = []
    attribution_rows: list[dict[str, Any]] = []
    lagged_returns: list[float] = []
    prev_equity = cfg.initial_equity
    rebalance_count = 0
    last_vol_scale = 1.0
    last_dd_scale = 1.0
    cadence = portfolio_config.rebalance_cadence_hours

    for t_idx in range(panel.decision_bars_ms.size):
        bar_ms = int(panel.decision_bars_ms[t_idx])
        bar_utc = _format_utc_ms(bar_ms)

        market_states: dict[str, BarMarketState] = {}
        for col_idx, sym in enumerate(panel.symbols):
            c_val = float(close_mat[t_idx, col_idx])
            mc_val = float(mark_close_mat[t_idx, col_idx])
            if not (
                math.isfinite(c_val) and c_val > 0.0 and math.isfinite(mc_val) and mc_val > 0.0
            ):
                continue
            h_val = float(high_mat[t_idx, col_idx])
            l_val = float(low_mat[t_idx, col_idx])
            mh_val = float(mark_high_mat[t_idx, col_idx])
            ml_val = float(mark_low_mat[t_idx, col_idx])
            qv_val = float(qvol_mat[t_idx, col_idx])
            market_states[sym] = BarMarketState(
                decision_bar_ms=bar_ms,
                open_time_ms=bar_ms - HOUR_MS,
                close=c_val,
                high=h_val if math.isfinite(h_val) and h_val >= c_val else c_val,
                low=l_val if math.isfinite(l_val) and 0.0 < l_val <= c_val else c_val,
                quote_volume=qv_val if math.isfinite(qv_val) and qv_val >= 0.0 else 0.0,
                mark_close=mc_val,
                mark_high=mh_val if math.isfinite(mh_val) and mh_val >= mc_val else mc_val,
                mark_low=ml_val if math.isfinite(ml_val) and 0.0 < ml_val <= mc_val else mc_val,
            )

        broker.advance_bar(bar_ms, market_states)

        bar_funding_pnl = 0.0
        due_settlements = funding_schedule.get(t_idx)
        if due_settlements:
            settled = broker.settle_funding(bar_ms, due_settlements)
            bar_funding_pnl = sum(ev.cash_flow for ev in settled)

        snap_pre = broker.get_account_snapshot()
        if t_idx > 0:
            if prev_equity > 0.0 and not snap_pre.liquidated:
                lagged_returns.append((snap_pre.equity / prev_equity) - 1.0)
            else:
                lagged_returns.append(0.0)

        positions = broker.get_positions()
        force_syms = tuple(
            panel.symbols[col_idx]
            for col_idx in range(len(panel.symbols))
            if bool(force_flatten_matrix[t_idx, col_idx])
        )
        exited_held = any(
            (sym in force_syms)
            or (
                sym in panel.symbols
                and not bool(panel.universe_mask[t_idx, panel.symbols.index(sym)])
            )
            for sym in positions
        )
        urgent_dd_half = snap_pre.drawdown >= risk.drawdown_half_threshold and last_dd_scale > 0.5
        urgent_kill = (
            snap_pre.drawdown >= risk.drawdown_kill_threshold or engine.kill_switch_triggered
        )
        is_cadence_bar = ((bar_ms // HOUR_MS) % cadence) == 0

        bar_fees = 0.0
        bar_slippage = 0.0
        bar_turnover = 0.0
        bar_fill_count = 0
        rebalanced = False

        cur_exposures: dict[str, float] = {}
        for sym in panel.symbols:
            pos = positions.get(sym)
            cur_exposures[sym] = (
                (pos.notional / snap_pre.equity)
                if (pos is not None and snap_pre.equity > 0.0)
                else 0.0
            )
        bar_factor_slices: Mapping[str, npt.NDArray[np.float64]] = {
            fname: mat[t_idx] for fname, mat in factor_outputs.items()
        }

        if not snap_pre.liquidated and (
            is_cadence_bar or exited_held or urgent_dd_half or urgent_kill
        ):
            lagged_vol = compute_lagged_annual_volatility(
                lagged_returns,
                lookback_bars=risk.vol_lookback_bars,
                min_observations=risk.vol_min_observations,
                annualization_hours=risk.annualization_hours,
            )
            macro_sig = compute_causal_macro_offset(
                macro_ref_series[: t_idx + 1],
                risk.macro_offset,
            )

            decision = engine.decide_bar(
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
            last_vol_scale = decision.vol_scale
            last_dd_scale = decision.drawdown_scale

            # Execute strictly on contracts with fresh market state at this Decision Bar
            exec_targets = {
                sym: exp for sym, exp in decision.target_exposures.items() if sym in market_states
            }
            exec_force = tuple(
                sym for sym in decision.force_flattened_symbols if sym in market_states
            )
            rebal_res = broker.execute_target_exposures(
                bar_ms,
                exec_targets,
                force_flatten_symbols=exec_force,
                reason="kill_switch" if decision.kill_switch_triggered else "rebalance",
            )
            rebalanced = True
            rebalance_count += 1
            bar_fill_count = len(rebal_res.fills)
            bar_fees = sum(f.fee for f in rebal_res.fills)
            bar_slippage = sum(f.slippage_cost for f in rebal_res.fills)
            if snap_pre.equity > 0.0:
                bar_turnover = sum(f.notional for f in rebal_res.fills) / snap_pre.equity

            _append_attribution_rows(
                attribution_rows,
                bar_utc=bar_utc,
                attribution=decision.attribution,
            )
        else:
            held_attr = engine.attribute_held_bar(
                decision_bar_ms=bar_ms,
                symbols=panel.symbols,
                universe_mask=panel.universe_mask[t_idx],
                factor_values=bar_factor_slices,
                current_exposures=cur_exposures,
            )
            _append_attribution_rows(
                attribution_rows,
                bar_utc=bar_utc,
                attribution=held_attr,
            )

        snap_post = broker.get_account_snapshot()
        prev_equity = snap_post.equity
        equity_rows.append(
            {
                "decision_bar_ms": bar_ms,
                "decision_bar_utc": bar_utc,
                "wallet_balance": snap_post.wallet_balance,
                "unrealized_pnl": snap_post.unrealized_pnl,
                "equity": snap_post.equity,
                "peak_equity": snap_post.peak_equity,
                "drawdown": snap_post.drawdown,
                "gross_leverage": snap_post.gross_leverage,
                "net_exposure": snap_post.net_exposure,
                "vol_scale": last_vol_scale,
                "drawdown_scale": last_dd_scale,
                "kill_switch_triggered": engine.kill_switch_triggered,
                "liquidated": snap_post.liquidated,
                "rebalanced": rebalanced,
                "bar_fees": bar_fees,
                "bar_slippage_cost": bar_slippage,
                "bar_funding_pnl": bar_funding_pnl,
                "bar_turnover": bar_turnover,
                "fill_count": bar_fill_count,
            }
        )

    equity_curve = pd.DataFrame(equity_rows)
    attribution_frame = (
        pd.DataFrame(attribution_rows)
        if attribution_rows
        else pa.Table.from_pylist([], schema=ATTRIBUTION_SCHEMA).to_pandas()
    )
    final_snap = broker.get_account_snapshot()
    reconciliation = broker.reconcile()

    metrics = _compute_backtest_metrics(
        equity_curve=equity_curve,
        initial_equity=cfg.initial_equity,
        rebalance_count=rebalance_count,
        total_fills=len(broker.fills),
        final_snap=final_snap,
        kill_switch_triggered=engine.kill_switch_triggered,
    )

    return BacktestResult(
        portfolio_name=portfolio_config.name,
        metrics=metrics,
        equity_curve=equity_curve,
        attribution_frame=attribution_frame,
        fills=broker.fills,
        funding_events=broker.funding_events,
        liquidation_events=broker.liquidation_events,
        reconciliation=reconciliation,
    )
