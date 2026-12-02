"""Pure-CPU Binance USD-M public Mainnet feed (REST + optional outer MarketStream)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pandas as pd

from alphagpt_binance.data.models import (
    HOUR_MS,
    ContractSpec,
    DataEndpoints,
    MarginBracket,
)
from alphagpt_binance.data.sources import (
    RawFundingRow,
    RawKlineRow,
    fetch_book_tickers,
    fetch_exchange_contract_specs,
    fetch_funding_intervals,
    fetch_margin_brackets,
    fetch_premium_index,
    fetch_rest_funding_rates,
    fetch_rest_klines,
    fetch_rest_metrics_5m,
)
from alphagpt_binance.data.store import ParquetMarketStore
from alphagpt_binance.data.validation import aggregate_metrics_5m_to_1h, snap_settlement_hour_ms
from alphagpt_binance.execution.broker import (
    BarMarketState,
    ExecutionError,
    FundingSettlementInput,
)
from alphagpt_binance.factors.ast import CANONICAL_FIELDS
from alphagpt_binance.factors.panel import FactorPanel, _align_causal_funding
from alphagpt_binance.runtime.clock import Clock
from alphagpt_binance.runtime.http import HttpTransport
from alphagpt_binance.runtime.stream import (
    BookTickerEvent,
    ClosedKlineEvent,
    MarketStream,
    MarkPriceEvent,
)

_METRIC_FIELDS: frozenset[str] = frozenset(
    {
        "open_interest",
        "open_interest_value",
        "top_trader_account_ls_ratio",
        "top_trader_position_ls_ratio",
        "global_account_ls_ratio",
        "taker_buy_sell_vol_ratio",
    }
)

_REQUIRED_EXECUTION_FIELDS: tuple[str, ...] = (
    "close",
    "high",
    "low",
    "quote_volume",
    "mark_close",
    "mark_high",
    "mark_low",
)


@dataclass(frozen=True, slots=True)
class DecisionBarSnapshot:
    """Strictly causal market snapshot emitted at one closed 1-hour Decision Bar."""

    decision_bar_ms: int
    panel: FactorPanel
    market_states: Mapping[str, BarMarketState]
    funding_settlements: tuple[FundingSettlementInput, ...]
    book_tickers: Mapping[str, BookTickerEvent]
    force_flatten_symbols: tuple[str, ...] = ()
    event_received_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class PublicMainnetFeedConfig:
    """Configuration for the pure-CPU public Mainnet market feed (zero private keys)."""

    endpoints: DataEndpoints = field(default_factory=DataEndpoints)
    symbols: tuple[str, ...] | None = None
    store_dir: Path | None = None
    warmup_bars: int = 168
    required_fields: tuple[str, ...] = _REQUIRED_EXECUTION_FIELDS
    poll_interval_seconds: float = 5.0
    max_history_bars: int = 720
    once: bool = False


@dataclass(slots=True)
class _BarRowData:
    open_time_ms: int
    decision_bar_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    trade_count: float
    taker_buy_volume: float
    taker_buy_quote_volume: float
    mark_open: float
    mark_high: float
    mark_low: float
    mark_close: float
    index_open: float
    index_high: float
    index_low: float
    index_close: float
    premium_open: float
    premium_high: float
    premium_low: float
    premium_close: float
    open_interest: float = math.nan
    open_interest_value: float = math.nan
    top_trader_account_ls_ratio: float = math.nan
    top_trader_position_ls_ratio: float = math.nan
    global_account_ls_ratio: float = math.nan
    taker_buy_sell_vol_ratio: float = math.nan


class PublicMainnetFeed:
    """Public Binance USD-M feed combining public REST history and optional outer MarketStream.

    Strictly uses public Binance USD-M endpoints (never sends API keys or HMAC signatures)
    and maintains a causal rolling history window to build exact `[T, N]` `FactorPanel`
    inputs at each closed `Decision Bar`.
    """

    def __init__(
        self,
        *,
        http: HttpTransport,
        clock: Clock,
        config: PublicMainnetFeedConfig | None = None,
        market_stream: MarketStream | None = None,
        wait_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._http = http
        self._clock = clock
        self._config = config if config is not None else PublicMainnetFeedConfig()
        self._stream = market_stream
        self._wait_fn = wait_fn

        needed = set(_REQUIRED_EXECUTION_FIELDS) | set(self._config.required_fields)
        unknown = needed - CANONICAL_FIELDS
        if unknown:
            raise ExecutionError(f"Unknown canonical field(s) requested: {sorted(unknown)}")
        self._fields: tuple[str, ...] = tuple(sorted(needed))
        self._need_metrics: bool = bool(needed & _METRIC_FIELDS)
        self._need_funding_field: bool = "funding_rate" in needed

        self._specs: dict[str, ContractSpec] = {}
        self._brackets: dict[str, tuple[MarginBracket, ...]] = {}
        self._symbols: tuple[str, ...] = ()
        self._bars_by_symbol: dict[str, dict[int, _BarRowData]] = {}
        self._funding_by_symbol: dict[str, dict[int, tuple[float, int]]] = {}
        self._latest_bbo: dict[str, BookTickerEvent] = {}
        self._latest_mark: dict[str, MarkPriceEvent] = {}
        self._pending_stream_klines: dict[int, dict[str, ClosedKlineEvent]] = {}
        self._last_polled_bar_ms: int = 0
        self._last_event_received_at_ms: int = 0
        self._bootstrapped: bool = False

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def contract_specs(self) -> Mapping[str, ContractSpec]:
        return MappingProxyType(self._specs)

    @property
    def margin_brackets(self) -> Mapping[str, tuple[MarginBracket, ...]]:
        return MappingProxyType(self._brackets)

    @property
    def last_event_received_at_ms(self) -> int:
        return self._last_event_received_at_ms

    def bootstrap(self, *, resume_from_bar_ms: int = 0) -> None:
        """Load public contract metadata and causal warmup history."""
        now_ms = self._clock.now_ms()
        endpoints = self._config.endpoints

        funding_intervals = fetch_funding_intervals(self._http, endpoints)
        exchange_specs = fetch_exchange_contract_specs(
            self._http,
            endpoints,
            funding_intervals=funding_intervals,
            synced_at_ms=now_ms,
        )
        raw_brackets = fetch_margin_brackets(
            self._http,
            endpoints,
            exchange_specs=exchange_specs,
            synced_at_ms=now_ms,
        )

        if self._config.symbols is not None:
            resolved_symbols = tuple(
                dict.fromkeys(sym.strip().upper() for sym in self._config.symbols if sym.strip())
            )
            missing = [sym for sym in resolved_symbols if sym not in exchange_specs]
            if missing:
                raise ExecutionError(
                    f"Contract(s) missing from public exchangeInfo metadata: {missing}"
                )
        else:
            resolved_symbols = tuple(
                sorted(
                    sym
                    for sym, spec in exchange_specs.items()
                    if spec.contract_type == "PERPETUAL"
                    and spec.quote_asset == "USDT"
                    and spec.status == "TRADING"
                )
            )
        if not resolved_symbols:
            raise ExecutionError("No active USD-M perpetual contracts available for Dry-Run Mode")

        self._symbols = resolved_symbols
        self._specs = {sym: exchange_specs[sym] for sym in resolved_symbols}
        self._brackets = {
            sym: tuple(raw_brackets.get(sym, ())) for sym in resolved_symbols if sym in raw_brackets
        }
        self._bars_by_symbol = {sym: {} for sym in resolved_symbols}
        self._funding_by_symbol = {sym: {} for sym in resolved_symbols}

        latest_closed_ms = (now_ms // HOUR_MS) * HOUR_MS
        if self._config.warmup_bars > 0:
            if self._stream is not None:
                warmup_end_ms = resume_from_bar_ms if resume_from_bar_ms > 0 else latest_closed_ms
            else:
                # In REST polling mode, warm up history prior to the latest closed Decision Bar
                # when that bar has not yet been processed, so the first poll emits it cleanly.
                if resume_from_bar_ms >= latest_closed_ms:
                    warmup_end_ms = latest_closed_ms
                else:
                    warmup_end_ms = max(0, latest_closed_ms - HOUR_MS)

            if warmup_end_ms > 0:
                warmup_start_open_ms = max(0, warmup_end_ms - self._config.warmup_bars * HOUR_MS)
                self._load_warmup_history(
                    start_open_ms=warmup_start_open_ms,
                    end_decision_bar_ms=warmup_end_ms,
                )
            self._last_polled_bar_ms = max(resume_from_bar_ms, warmup_end_ms)
        else:
            self._last_polled_bar_ms = resume_from_bar_ms

        if self._stream is not None:
            self._stream.subscribe(self._symbols)

        self._last_event_received_at_ms = now_ms
        self._bootstrapped = True

    def _load_warmup_history(
        self,
        *,
        start_open_ms: int,
        end_decision_bar_ms: int,
    ) -> None:
        if start_open_ms >= end_decision_bar_ms:
            return

        store: ParquetMarketStore | None = (
            ParquetMarketStore(self._config.store_dir)
            if self._config.store_dir is not None and self._config.store_dir.exists()
            else None
        )

        for sym in self._symbols:
            latest_loaded_ms = start_open_ms
            if store is not None:
                bars_df = store.read_bars_1h(
                    sym,
                    start_open_ms=start_open_ms,
                    end_decision_bar_ms=end_decision_bar_ms,
                )
                if not bars_df.empty:
                    for row in bars_df.itertuples(index=False):
                        dec_ms = int(row.decision_bar_ms)
                        self._bars_by_symbol[sym][dec_ms] = _BarRowData(
                            open_time_ms=int(row.open_time_ms),
                            decision_bar_ms=dec_ms,
                            open=float(row.open),
                            high=float(row.high),
                            low=float(row.low),
                            close=float(row.close),
                            volume=float(row.volume),
                            quote_volume=float(row.quote_volume),
                            trade_count=float(row.trade_count),
                            taker_buy_volume=float(row.taker_buy_volume),
                            taker_buy_quote_volume=float(row.taker_buy_quote_volume),
                            mark_open=float(row.mark_open),
                            mark_high=float(row.mark_high),
                            mark_low=float(row.mark_low),
                            mark_close=float(row.mark_close),
                            index_open=float(row.index_open),
                            index_high=float(row.index_high),
                            index_low=float(row.index_low),
                            index_close=float(row.index_close),
                            premium_open=float(row.premium_open),
                            premium_high=float(row.premium_high),
                            premium_low=float(row.premium_low),
                            premium_close=float(row.premium_close),
                            open_interest=float(row.open_interest),
                            open_interest_value=float(row.open_interest_value),
                            top_trader_account_ls_ratio=float(row.top_trader_account_ls_ratio),
                            top_trader_position_ls_ratio=float(row.top_trader_position_ls_ratio),
                            global_account_ls_ratio=float(row.global_account_ls_ratio),
                            taker_buy_sell_vol_ratio=float(row.taker_buy_sell_vol_ratio),
                        )
                    latest_loaded_ms = int(bars_df["decision_bar_ms"].max())

                fund_df = store.read_funding_rates(
                    sym,
                    start_ms=max(0, start_open_ms - 8 * HOUR_MS),
                    end_ms=end_decision_bar_ms,
                )
                if not fund_df.empty:
                    for frow in fund_df.itertuples(index=False):
                        self._funding_by_symbol[sym][int(frow.funding_time_ms)] = (
                            float(frow.funding_rate),
                            int(frow.funding_interval_hours),
                        )

            if latest_loaded_ms < end_decision_bar_ms:
                self._fetch_rest_range_into_history(
                    symbol=sym,
                    start_open_ms=latest_loaded_ms,
                    end_decision_bar_ms=end_decision_bar_ms,
                )

    def _fetch_rest_range_into_history(
        self,
        *,
        symbol: str,
        start_open_ms: int,
        end_decision_bar_ms: int,
        stream_klines: Mapping[int, ClosedKlineEvent] | None = None,
    ) -> None:
        if start_open_ms >= end_decision_bar_ms:
            return
        spec = self._specs[symbol]
        endpoints = self._config.endpoints

        klines_by_open: dict[int, RawKlineRow] = {}
        if stream_klines is not None:
            for ev in stream_klines.values():
                klines_by_open[ev.open_time_ms] = RawKlineRow(
                    open_time_ms=ev.open_time_ms,
                    open=ev.open,
                    high=ev.high,
                    low=ev.low,
                    close=ev.close,
                    volume=ev.volume,
                    close_time_ms=ev.close_time_ms,
                    quote_volume=ev.quote_volume,
                    trade_count=ev.trade_count,
                    taker_buy_volume=ev.taker_buy_volume,
                    taker_buy_quote_volume=ev.taker_buy_quote_volume,
                )
        else:
            for row in fetch_rest_klines(
                self._http,
                endpoints,
                symbol=symbol,
                pair=spec.pair,
                dataset="klines",
                start_ms=start_open_ms,
                end_ms=end_decision_bar_ms,
            ):
                klines_by_open[row.open_time_ms] = row

        if not klines_by_open:
            return

        mark_by_open = {
            r.open_time_ms: r
            for r in fetch_rest_klines(
                self._http,
                endpoints,
                symbol=symbol,
                pair=spec.pair,
                dataset="markPriceKlines",
                start_ms=start_open_ms,
                end_ms=end_decision_bar_ms,
            )
        }
        index_by_open = {
            r.open_time_ms: r
            for r in fetch_rest_klines(
                self._http,
                endpoints,
                symbol=symbol,
                pair=spec.pair,
                dataset="indexPriceKlines",
                start_ms=start_open_ms,
                end_ms=end_decision_bar_ms,
            )
        }
        prem_by_open = {
            r.open_time_ms: r
            for r in fetch_rest_klines(
                self._http,
                endpoints,
                symbol=symbol,
                pair=spec.pair,
                dataset="premiumIndexKlines",
                start_ms=start_open_ms,
                end_ms=end_decision_bar_ms,
            )
        }

        fund_start = max(0, start_open_ms - spec.funding_interval_hours * HOUR_MS)
        raw_funding: list[RawFundingRow] = fetch_rest_funding_rates(
            self._http,
            endpoints,
            symbol=symbol,
            start_ms=fund_start,
            end_ms=end_decision_bar_ms,
        )
        for frow in raw_funding:
            ft = snap_settlement_hour_ms(frow.funding_time_ms, symbol=symbol)
            interval = frow.funding_interval_hours or spec.funding_interval_hours
            self._funding_by_symbol[symbol][ft] = (frow.funding_rate, interval)

        sorted_opens = sorted(klines_by_open)
        metrics_by_open: dict[int, dict[str, float]] = {}
        if self._need_metrics:
            raw_metrics = fetch_rest_metrics_5m(
                self._http,
                endpoints,
                symbol=symbol,
                start_ms=start_open_ms,
                end_ms=end_decision_bar_ms,
                include_start=True,
            )
            agg = aggregate_metrics_5m_to_1h(sorted_opens, raw_metrics)
            for idx, open_ms in enumerate(sorted_opens):
                metrics_by_open[open_ms] = {
                    field_name: float(getattr(agg, field_name)[idx])
                    for field_name in _METRIC_FIELDS
                }

        cached_mark = self._latest_mark.get(symbol)
        for open_ms in sorted_opens:
            k = klines_by_open[open_ms]
            dec_ms = open_ms + HOUR_MS
            m = mark_by_open.get(open_ms)
            ix = index_by_open.get(open_ms)
            pr = prem_by_open.get(open_ms)

            fallback_mark = cached_mark.mark_price if cached_mark is not None else k.close
            fallback_index = cached_mark.index_price if cached_mark is not None else k.close
            m_vals = metrics_by_open.get(open_ms, {})

            self._bars_by_symbol[symbol][dec_ms] = _BarRowData(
                open_time_ms=open_ms,
                decision_bar_ms=dec_ms,
                open=k.open,
                high=k.high,
                low=k.low,
                close=k.close,
                volume=k.volume,
                quote_volume=k.quote_volume,
                trade_count=float(k.trade_count),
                taker_buy_volume=k.taker_buy_volume,
                taker_buy_quote_volume=k.taker_buy_quote_volume,
                mark_open=m.open if m is not None else fallback_mark,
                mark_high=m.high if m is not None else fallback_mark,
                mark_low=m.low if m is not None else fallback_mark,
                mark_close=m.close if m is not None else fallback_mark,
                index_open=ix.open if ix is not None else fallback_index,
                index_high=ix.high if ix is not None else fallback_index,
                index_low=ix.low if ix is not None else fallback_index,
                index_close=ix.close if ix is not None else fallback_index,
                premium_open=pr.open if pr is not None else 0.0,
                premium_high=pr.high if pr is not None else 0.0,
                premium_low=pr.low if pr is not None else 0.0,
                premium_close=pr.close if pr is not None else 0.0,
                open_interest=m_vals.get("open_interest", math.nan),
                open_interest_value=m_vals.get("open_interest_value", math.nan),
                top_trader_account_ls_ratio=m_vals.get("top_trader_account_ls_ratio", math.nan),
                top_trader_position_ls_ratio=m_vals.get("top_trader_position_ls_ratio", math.nan),
                global_account_ls_ratio=m_vals.get("global_account_ls_ratio", math.nan),
                taker_buy_sell_vol_ratio=m_vals.get("taker_buy_sell_vol_ratio", math.nan),
            )

        self._trim_history(symbol)

    def _trim_history(self, symbol: str) -> None:
        max_bars = self._config.max_history_bars
        bars = self._bars_by_symbol[symbol]
        if max_bars > 0 and len(bars) > max_bars:
            sorted_keys = sorted(bars)
            for old_key in sorted_keys[: len(sorted_keys) - max_bars]:
                del bars[old_key]

    def _build_snapshot_for_bar(
        self,
        decision_bar_ms: int,
        *,
        event_received_at_ms: int,
    ) -> DecisionBarSnapshot:
        all_bars_set: set[int] = set()
        for sym in self._symbols:
            for b_ms in self._bars_by_symbol[sym]:
                if b_ms <= decision_bar_ms:
                    all_bars_set.add(b_ms)
        if decision_bar_ms not in all_bars_set:
            raise ExecutionError(
                f"No closed kline data available at Decision Bar {decision_bar_ms}"
            )

        sorted_bars = np.array(sorted(all_bars_set), dtype=np.int64)
        bar_to_row = {int(ts): idx for idx, ts in enumerate(sorted_bars)}
        n_bars = int(sorted_bars.size)
        n_syms = len(self._symbols)

        fields_arrays: dict[str, npt.NDArray[np.float64]] = {
            fname: np.full((n_bars, n_syms), np.nan, dtype=np.float64) for fname in self._fields
        }
        universe_mask = np.zeros((n_bars, n_syms), dtype=bool)
        market_states: dict[str, BarMarketState] = {}

        for col_idx, sym in enumerate(self._symbols):
            sym_bars = self._bars_by_symbol[sym]
            has_bar = np.zeros(n_bars, dtype=bool)
            for b_ms, row in sym_bars.items():
                if b_ms > decision_bar_ms:
                    continue
                r_idx = bar_to_row[b_ms]
                has_bar[r_idx] = True
                universe_mask[r_idx, col_idx] = True
                for fname in self._fields:
                    if fname == "funding_rate":
                        continue
                    fields_arrays[fname][r_idx, col_idx] = float(getattr(row, fname))

            if self._need_funding_field:
                f_items = sorted(self._funding_by_symbol[sym].items())
                if f_items:
                    f_df = pd.DataFrame(
                        {
                            "funding_time_ms": np.array([k for k, _ in f_items], dtype=np.int64),
                            "funding_rate": np.array([v[0] for _, v in f_items], dtype=np.float64),
                            "funding_interval_hours": np.array(
                                [v[1] for _, v in f_items], dtype=np.int64
                            ),
                        }
                    )
                    fields_arrays["funding_rate"][:, col_idx] = _align_causal_funding(
                        sorted_bars, has_bar, f_df
                    )

            cur_row = sym_bars.get(decision_bar_ms)
            if cur_row is not None:
                c_val = cur_row.close
                mc_val = cur_row.mark_close
                market_states[sym] = BarMarketState(
                    decision_bar_ms=decision_bar_ms,
                    open_time_ms=cur_row.open_time_ms,
                    close=c_val,
                    high=cur_row.high if cur_row.high >= c_val else c_val,
                    low=cur_row.low if 0.0 < cur_row.low <= c_val else c_val,
                    quote_volume=max(0.0, cur_row.quote_volume),
                    mark_close=mc_val,
                    mark_high=cur_row.mark_high if cur_row.mark_high >= mc_val else mc_val,
                    mark_low=cur_row.mark_low if 0.0 < cur_row.mark_low <= mc_val else mc_val,
                )

        panel = FactorPanel(
            decision_bars_ms=sorted_bars,
            symbols=self._symbols,
            fields=fields_arrays,
            universe_mask=universe_mask,
        )

        # Collect Funding Settlement events in (prev_bar_ms, decision_bar_ms] like BacktestBroker.
        prev_bar_ms = int(sorted_bars[-2]) if sorted_bars.size >= 2 else decision_bar_ms - HOUR_MS
        settlements: list[FundingSettlementInput] = []
        if sorted_bars.size >= 2:
            for sym in self._symbols:
                for f_time_ms, (rate, interval_hours) in sorted(
                    self._funding_by_symbol[sym].items()
                ):
                    if prev_bar_ms < f_time_ms <= decision_bar_ms:
                        settlements.append(
                            FundingSettlementInput(
                                funding_time_ms=f_time_ms,
                                symbol=sym,
                                funding_rate=rate,
                                funding_interval_hours=interval_hours,
                                mark_price=None,
                            )
                        )

        bbo_snapshot: dict[str, BookTickerEvent] = {}
        for sym in self._symbols:
            cached_bbo = self._latest_bbo.get(sym)
            if cached_bbo is not None:
                bbo_snapshot[sym] = cached_bbo

        return DecisionBarSnapshot(
            decision_bar_ms=decision_bar_ms,
            panel=panel,
            market_states=MappingProxyType(market_states),
            funding_settlements=tuple(settlements),
            book_tickers=MappingProxyType(bbo_snapshot),
            force_flatten_symbols=(),
            event_received_at_ms=event_received_at_ms,
        )

    def _enrich_stream_bar(
        self, decision_bar_ms: int, klines: Mapping[str, ClosedKlineEvent]
    ) -> None:
        open_ms = decision_bar_ms - HOUR_MS
        for sym, ev in klines.items():
            if sym not in self._specs:
                continue
            self._fetch_rest_range_into_history(
                symbol=sym,
                start_open_ms=open_ms,
                end_decision_bar_ms=decision_bar_ms,
                stream_klines={open_ms: ev},
            )

    def _next_from_stream(self) -> DecisionBarSnapshot | None:
        assert self._stream is not None
        expected = set(self._symbols)

        while True:
            # Flush any complete bar already buffered in chronological order.
            for pending_bar_ms in sorted(self._pending_stream_klines):
                if expected.issubset(self._pending_stream_klines[pending_bar_ms].keys()):
                    batch = self._pending_stream_klines.pop(pending_bar_ms)
                    self._enrich_stream_bar(pending_bar_ms, batch)
                    return self._build_snapshot_for_bar(
                        pending_bar_ms,
                        event_received_at_ms=self._last_event_received_at_ms,
                    )

            event = self._stream.next_event(timeout_seconds=self._config.poll_interval_seconds)
            if event is None:
                if self._pending_stream_klines:
                    next_bar_ms = min(self._pending_stream_klines)
                    batch = self._pending_stream_klines.pop(next_bar_ms)
                    self._enrich_stream_bar(next_bar_ms, batch)
                    return self._build_snapshot_for_bar(
                        next_bar_ms,
                        event_received_at_ms=self._last_event_received_at_ms,
                    )
                return None

            self._last_event_received_at_ms = max(
                self._last_event_received_at_ms,
                event.event_time_ms if event.event_time_ms > 0 else self._clock.now_ms(),
            )
            if isinstance(event, BookTickerEvent):
                self._latest_bbo[event.symbol] = event
            elif isinstance(event, MarkPriceEvent):
                self._latest_mark[event.symbol] = event
            elif isinstance(event, ClosedKlineEvent) and event.symbol in expected:
                self._pending_stream_klines.setdefault(event.decision_bar_ms, {})[event.symbol] = (
                    event
                )

    def _refresh_rest_bbo_and_mark(self) -> None:
        endpoints = self._config.endpoints
        tickers = fetch_book_tickers(self._http, endpoints, symbols=self._symbols)
        for sym, snap in tickers.items():
            self._latest_bbo[sym] = BookTickerEvent(
                symbol=sym,
                bid_price=snap.bid_price,
                ask_price=snap.ask_price,
                bid_qty=snap.bid_qty,
                ask_qty=snap.ask_qty,
                event_time_ms=snap.time_ms or self._clock.now_ms(),
            )
        premium = fetch_premium_index(self._http, endpoints, symbols=self._symbols)
        for sym, psnap in premium.items():
            self._latest_mark[sym] = MarkPriceEvent(
                symbol=sym,
                mark_price=psnap.mark_price,
                index_price=psnap.index_price,
                funding_rate=psnap.last_funding_rate,
                next_funding_time_ms=psnap.next_funding_time_ms,
                event_time_ms=psnap.time_ms or self._clock.now_ms(),
            )

    def _next_from_rest_poll(self) -> DecisionBarSnapshot | None:
        now_ms = self._clock.now_ms()
        latest_closed_ms = (now_ms // HOUR_MS) * HOUR_MS
        if latest_closed_ms <= 0:
            return None

        if self._last_polled_bar_ms == 0:
            target_bar_ms = latest_closed_ms
        else:
            target_bar_ms = self._last_polled_bar_ms + HOUR_MS

        if target_bar_ms > latest_closed_ms:
            if self._config.once:
                return None
            wait_seconds = max(
                0.0,
                min(
                    self._config.poll_interval_seconds,
                    (target_bar_ms - now_ms) / 1000.0,
                ),
            )
            if self._wait_fn is not None:
                self._wait_fn(wait_seconds)
            else:
                self._clock.sleep(wait_seconds)
            now_ms = self._clock.now_ms()
            latest_closed_ms = (now_ms // HOUR_MS) * HOUR_MS
            if target_bar_ms > latest_closed_ms:
                return None

        self._refresh_rest_bbo_and_mark()
        for sym in self._symbols:
            self._fetch_rest_range_into_history(
                symbol=sym,
                start_open_ms=target_bar_ms - HOUR_MS,
                end_decision_bar_ms=target_bar_ms,
            )
        self._last_polled_bar_ms = target_bar_ms
        self._last_event_received_at_ms = self._clock.now_ms()
        return self._build_snapshot_for_bar(
            target_bar_ms,
            event_received_at_ms=self._last_event_received_at_ms,
        )

    def next_decision_bar(self) -> DecisionBarSnapshot | None:
        """Return the next closed Decision Bar snapshot, or None when stream/poll concludes."""
        if not self._bootstrapped:
            self.bootstrap()
        if self._stream is not None:
            return self._next_from_stream()
        return self._next_from_rest_poll()

    def close(self) -> None:
        """Close the underlying MarketStream if attached."""
        if self._stream is not None:
            self._stream.close()
