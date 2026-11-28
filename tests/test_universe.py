"""End-to-end behavior tests for the causal dynamic Universe builder and CLI.

Tests operate directly against real `ParquetMarketStore` Parquet files in temporary
directories and inject only at the pre-agreed outer `RuntimeContext` (`Clock` /
`HttpTransport`) seam for CLI invocations.
"""

from __future__ import annotations

import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from alphagpt_binance.cli.main import RuntimeContext, run_cli
from alphagpt_binance.data import (
    ContractSpec,
    ParquetMarketStore,
    UniverseConfig,
    UniverseEvent,
    UniverseSummary,
    build_dynamic_universe,
)
from alphagpt_binance.data.store import FUNDING_RATES_SCHEMA
from alphagpt_binance.runtime import HttpResponse, InMemoryHttpTransport, ManualClock

HOUR_MS = 3_600_000
DAY_MS = 86_400_000


def _utc_ms(year: int, month: int, day: int, hour: int = 0) -> int:
    return int(datetime(year, month, day, hour, 0, tzinfo=UTC).timestamp() * 1000)


def _make_bars_frame(
    symbol: str,
    *,
    start_ms: int,
    hours: int,
    hourly_quote_volumes: float | np.ndarray,
    price: float = 100.0,
) -> pd.DataFrame:
    opens = start_ms + np.arange(hours, dtype=np.int64) * HOUR_MS
    closes = opens + HOUR_MS - 1
    decisions = opens + HOUR_MS
    if isinstance(hourly_quote_volumes, np.ndarray):
        qvol = hourly_quote_volumes.astype(np.float64)
    else:
        qvol = np.full(hours, float(hourly_quote_volumes), dtype=np.float64)
    vol = qvol / price
    px = np.full(hours, price, dtype=np.float64)
    nan_col = np.full(hours, math.nan, dtype=np.float64)
    return pd.DataFrame(
        {
            "symbol": [symbol] * hours,
            "open_time_ms": opens,
            "close_time_ms": closes,
            "decision_bar_ms": decisions,
            "open": px,
            "high": px * 1.01,
            "low": px * 0.99,
            "close": px,
            "volume": vol,
            "quote_volume": qvol,
            "trade_count": np.full(hours, 100, dtype=np.int64),
            "taker_buy_volume": vol * 0.5,
            "taker_buy_quote_volume": qvol * 0.5,
            "mark_open": px,
            "mark_high": px * 1.01,
            "mark_low": px * 0.99,
            "mark_close": px,
            "index_open": px,
            "index_high": px * 1.01,
            "index_low": px * 0.99,
            "index_close": px,
            "premium_open": np.zeros(hours, dtype=np.float64),
            "premium_high": np.zeros(hours, dtype=np.float64),
            "premium_low": np.zeros(hours, dtype=np.float64),
            "premium_close": np.zeros(hours, dtype=np.float64),
            "open_interest": nan_col,
            "open_interest_value": nan_col,
            "top_trader_account_ls_ratio": nan_col,
            "top_trader_position_ls_ratio": nan_col,
            "global_account_ls_ratio": nan_col,
            "taker_buy_sell_vol_ratio": nan_col,
            "metrics_sample_count": np.zeros(hours, dtype=np.int32),
        }
    )


def _make_contract_spec(
    symbol: str,
    *,
    contract_type: str = "PERPETUAL",
    status: str = "TRADING",
    base_asset: str | None = None,
    quote_asset: str = "USDT",
    margin_asset: str = "USDT",
    onboard_date_ms: int | None = None,
    delivery_date_ms: int | None = 4_133_404_800_000,
    synced_at_ms: int | None = None,
) -> ContractSpec:
    resolved_base = (
        base_asset
        if base_asset is not None
        else symbol.split("_", maxsplit=1)[0].removesuffix(quote_asset)
    )
    return ContractSpec(
        symbol=symbol,
        pair=symbol.split("_", maxsplit=1)[0],
        contract_type=contract_type,
        status=status,
        base_asset=resolved_base,
        quote_asset=quote_asset,
        margin_asset=margin_asset,
        onboard_date_ms=onboard_date_ms,
        delivery_date_ms=delivery_date_ms,
        price_precision=2,
        quantity_precision=3,
        tick_size=0.01,
        step_size=0.001,
        min_qty=0.001,
        min_notional=5.0,
        maint_margin_percent=2.5,
        required_margin_percent=5.0,
        funding_interval_hours=8,
        metadata_source="exchange_info",
        synced_at_ms=synced_at_ms if synced_at_ms is not None else _utc_ms(2026, 1, 1),
    )


def _write_store_fixture(
    store_dir: Path,
    *,
    bars_by_symbol: dict[str, pd.DataFrame],
    specs: list[ContractSpec],
) -> ParquetMarketStore:
    store = ParquetMarketStore(store_dir)
    empty_funding = pd.DataFrame({field.name: [] for field in FUNDING_RATES_SCHEMA})
    with store.transaction() as tx:
        for symbol, bars_df in bars_by_symbol.items():
            tx.prepare_symbol_partitions(
                symbol=symbol,
                bars_frame=bars_df,
                funding_frame=empty_funding,
            )
        tx.prepare_metadata(
            contracts=specs,
            brackets=[],
            manifest={"schema_version": 1},
        )
        tx.commit()
    return store


def test_universe_excludes_delivery_stablecoin_index_and_requires_30_day_continuous_listing(
    tmp_path: Path,
) -> None:
    """Verify contract filtering, 30-day listing age, and monthly/weekly UTC 00:00 boundaries."""
    # 2024-01-01 is a Monday. Run 65 days (1560 hours) through 2024-03-06 00:00 UTC.
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_hours = 65 * 24

    # Eligible perpetuals listed from 2024-01-01 with distinct 30d rolling quote volumes.
    bars: dict[str, pd.DataFrame] = {
        "BTCUSDT": _make_bars_frame(
            "BTCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=5000.0
        ),
        "ETHUSDT": _make_bars_frame(
            "ETHUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=4000.0
        ),
        "SOLUSDT": _make_bars_frame(
            "SOLUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=3000.0
        ),
        # Newly listed perpetual on 2024-01-15: < 30 days on 2024-02-01 and 2024-02-12,
        # >= 30 days by 2024-02-19 (weekly) and 2024-03-01 (monthly) with highest volume!
        "NEWUSDT": _make_bars_frame(
            "NEWUSDT",
            start_ms=_utc_ms(2024, 1, 15, 0),
            hours=(65 - 14) * 24,
            hourly_quote_volumes=9000.0,
        ),
        # Excluded contracts with huge quote volume to prove they are filtered, not outranked.
        "BTCUSDT_240628": _make_bars_frame(
            "BTCUSDT_240628", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=99_000.0
        ),
        "USDCUSDT": _make_bars_frame(
            "USDCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=98_000.0
        ),
        "FDUSDUSDT": _make_bars_frame(
            "FDUSDUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=97_000.0
        ),
        "BTCDOMUSDT": _make_bars_frame(
            "BTCDOMUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=96_000.0
        ),
        "DEFIUSDT": _make_bars_frame(
            "DEFIUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=95_000.0
        ),
        "ETHUSDC": _make_bars_frame(
            "ETHUSDC", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=94_000.0
        ),
    }
    specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms),
        _make_contract_spec("ETHUSDT", onboard_date_ms=start_ms),
        _make_contract_spec("SOLUSDT", onboard_date_ms=start_ms),
        _make_contract_spec("NEWUSDT", onboard_date_ms=_utc_ms(2024, 1, 15, 0)),
        _make_contract_spec(
            "BTCUSDT_240628", contract_type="NEXT_QUARTER", onboard_date_ms=start_ms
        ),
        _make_contract_spec("USDCUSDT", base_asset="USDC", onboard_date_ms=start_ms),
        _make_contract_spec("FDUSDUSDT", base_asset="FDUSD", onboard_date_ms=start_ms),
        _make_contract_spec("BTCDOMUSDT", base_asset="BTCDOM", onboard_date_ms=start_ms),
        _make_contract_spec("DEFIUSDT", base_asset="DEFI", onboard_date_ms=start_ms),
        _make_contract_spec(
            "ETHUSDC",
            base_asset="ETH",
            quote_asset="USDC",
            margin_asset="USDC",
            onboard_date_ms=start_ms,
        ),
    ]
    store = _write_store_fixture(tmp_path / "store", bars_by_symbol=bars, specs=specs)

    weekly_res = build_dynamic_universe(
        store,
        UniverseConfig(frequency="weekly", enter_rank=25, exit_rank=35, min_listing_days=30),
    )

    # All excluded contracts must never be tradable and must be recorded with reasons.
    for excluded in (
        "BTCUSDT_240628",
        "USDCUSDT",
        "FDUSDUSDT",
        "BTCDOMUSDT",
        "DEFIUSDT",
        "ETHUSDC",
    ):
        assert not bool(weekly_res.tradable_mask[excluded].any())
        assert excluded in weekly_res.excluded_contracts

    # On 2024-01-29 (Monday, only 28 days of history), nobody has 30 days yet.
    assert weekly_res.members_at(_utc_ms(2024, 1, 29, 0)) == ()

    # On 2024-02-05 (Monday, 35 days since Jan 1; 21 days since Jan 15):
    # BTC/ETH/SOL qualify, NEWUSDT does NOT yet have 30 days.
    assert weekly_res.members_at(_utc_ms(2024, 2, 5, 0)) == ("BTCUSDT", "ETHUSDT", "SOLUSDT")

    # On 2024-02-12 (Monday, 28 days since Jan 15): NEWUSDT still ineligible.
    assert weekly_res.members_at(_utc_ms(2024, 2, 12, 0)) == ("BTCUSDT", "ETHUSDT", "SOLUSDT")

    # On 2024-02-19 (Monday, 35 days since Jan 15): NEWUSDT now qualifies and ranks #1!
    assert weekly_res.members_at(_utc_ms(2024, 2, 19, 0)) == (
        "NEWUSDT",
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
    )

    # Monthly schedule: 2024-02-01 (31 days since Jan 1) admits BTC/ETH/SOL,
    # 2024-03-01 (46 days since Jan 15) admits NEWUSDT.
    monthly_res = build_dynamic_universe(
        store,
        UniverseConfig(frequency="monthly", enter_rank=25, exit_rank=35, min_listing_days=30),
    )
    assert [snap.decision_bar_ms for snap in monthly_res.snapshots] == [
        _utc_ms(2024, 2, 1, 0),
        _utc_ms(2024, 3, 1, 0),
    ]
    assert monthly_res.members_at(_utc_ms(2024, 2, 1, 0)) == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert monthly_res.members_at(_utc_ms(2024, 2, 28, 23)) == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert monthly_res.members_at(_utc_ms(2024, 3, 1, 0)) == (
        "NEWUSDT",
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
    )


def test_universe_config_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="enter_rank"):
        UniverseConfig(enter_rank=0)
    with pytest.raises(ValueError, match="exit_rank"):
        UniverseConfig(enter_rank=30, exit_rank=25)
    with pytest.raises(ValueError, match="min_listing_days"):
        UniverseConfig(min_listing_days=0)
    with pytest.raises(ValueError, match="volume_lookback_days"):
        UniverseConfig(volume_lookback_days=0)
    with pytest.raises(ValueError, match="delisting_lead_hours"):
        UniverseConfig(delisting_lead_hours=-1)
    with pytest.raises(ValueError, match="frequency"):
        UniverseConfig(frequency="daily")  # type: ignore[arg-type]


def test_rank_persistence_band_suppresses_borderline_26_to_35_churn_and_tracks_turnover(
    tmp_path: Path,
) -> None:
    """Verify enter<=25 / exit>35 rank persistence band, re-entry gate, and churn suppression."""
    # 2024-01-01 (Monday) through 2024-05-06 (Monday): 126 days = 18 weeks.
    # Rebalance Mondays after 30d warmup:
    #   W5  = 2024-02-05 (day 35)
    #   W6  = 2024-02-12 (day 42)
    #   W7  = 2024-02-19 (day 49)
    #   W8  = 2024-02-26 (day 56)
    #   W9  = 2024-03-04 (day 63)
    #   W10 = 2024-03-11 (day 70)
    #   W11 = 2024-03-18 (day 77)
    #   W12 = 2024-03-25 (day 84)
    #   W13 = 2024-04-01 (day 91)
    #   W14 = 2024-04-08 (day 98)
    #   W15 = 2024-04-15 (day 105)
    #   W16 = 2024-04-22 (day 112)
    #   W17 = 2024-04-29 (day 119)
    #   W18 = 2024-05-06 (day 126)
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_days = 126
    total_hours = total_days * 24

    # Create 40 eligible perpetual contracts C01USDT..C40USDT.
    # Base hourly quote volumes: C01=4000, C02=3900, ..., C40=100.
    qvols: dict[str, np.ndarray] = {}
    for rank_idx in range(1, 41):
        sym = f"C{rank_idx:02d}USDT"
        qvols[sym] = np.full(total_hours, float(4100 - rank_idx * 100), dtype=np.float64)

    # Use a 7-day rolling lookback in the oscillation phase? No, test with the REAL 30-day
    # rolling lookback! A big enough volume burst over 7 days shifts the 30-day sum cleanly.
    # Let's engineer exact 30-day rolling volume regimes:
    # 1) Days 0..35 (before W5 = Feb 5): static base ranks C01..C40 -> W5 admits C01..C25 (25).
    # 2) Days 35..42 (before W6 = Feb 12): boost C26 & C27 so their 30d sums beat C24 & C25,
    #    putting C26=#24, C27=#25, C24=#26, C25=#27 (both still <= 35!).
    #    Base 30d sums (720h): C24=1700*720=1.224M, C25=1600*720=1.152M, C26=1500*720=1.08M,
    #    C27=1400*720=1.008M, C23=1800*720=1.296M.
    #    Adding +1200/h for 7d (168h -> +201.6k) puts C26 at 1.2816M (#24, below C23=1.296M).
    #    Adding +1400/h for 7d (168h -> +235.2k) puts C27 at 1.2432M (#25, above C24=1.224M).
    qvols["C26USDT"][35 * 24 : 42 * 24] += 1200.0
    qvols["C27USDT"][35 * 24 : 42 * 24] += 1400.0

    # 3) Days 42..70 (before W7..W10): oscillate C24 & C25 back above C26 & C27, then back below,
    #    keeping C24..C27 strictly within ranks 24..30 so the persistence band keeps all four in
    #    (0 churn) while strict enter=25/exit=25 flips them in and out repeatedly!
    qvols["C24USDT"][42 * 24 : 49 * 24] += 1500.0
    qvols["C25USDT"][42 * 24 : 49 * 24] += 1500.0
    qvols["C26USDT"][49 * 24 : 56 * 24] += 1800.0
    qvols["C27USDT"][49 * 24 : 56 * 24] += 1800.0
    qvols["C24USDT"][56 * 24 : 63 * 24] += 1800.0
    qvols["C25USDT"][56 * 24 : 63 * 24] += 1800.0

    # 4) Days 63..98 (35 days of tiny volume for C25 -> its 30d sum collapses to 10*720 = 7.2k,
    #    way below C40's 72k -> rank #40 > 35 by W14 = Apr 8 -> C25 MUST EXIT!).
    qvols["C25USDT"][63 * 24 : 98 * 24] = 10.0

    # 5) Days 98..112 (2 weeks): C25 partially recovers to rank ~30 (between 26 and 35):
    #    C30 base 30d sum = 1100*720 = 792k, C35 = 600*720 = 432k, C25 currently ~10*720.
    #    Set C25 hourly qvol = 2000 for 14 days (336h -> 672k, plus 384h*10 = 3.84k -> ~676k,
    #    which sits between C31=720k and C32=648k -> rank #32! Must NOT re-enter since > 25!).
    qvols["C25USDT"][98 * 24 : 112 * 24] = 2000.0

    # 6) Days 112..126: C25 surges strongly so its 30d sum exceeds C20 (2100*720 = 1.512M),
    #    putting it well inside top 25 by W18 = May 6 -> MUST RE-ENTER!
    qvols["C25USDT"][112 * 24 : 126 * 24] = 4500.0

    bars = {
        sym: _make_bars_frame(sym, start_ms=start_ms, hours=total_hours, hourly_quote_volumes=arr)
        for sym, arr in qvols.items()
    }
    specs = [_make_contract_spec(sym, onboard_date_ms=start_ms) for sym in qvols]
    store = _write_store_fixture(tmp_path / "persistence_store", bars_by_symbol=bars, specs=specs)

    band_res = build_dynamic_universe(
        store,
        UniverseConfig(frequency="weekly", enter_rank=25, exit_rank=35, min_listing_days=30),
    )
    strict_res = build_dynamic_universe(
        store,
        UniverseConfig(frequency="weekly", enter_rank=25, exit_rank=25, min_listing_days=30),
    )

    # W5 (2024-02-05): initial entry of top 25 (C01..C25).
    w5 = _utc_ms(2024, 2, 5, 0)
    assert len(band_res.members_at(w5)) == 25
    assert set(band_res.members_at(w5)) == {f"C{i:02d}USDT" for i in range(1, 26)}

    # W6 (2024-02-12): C26 & C27 enter top 25 while C24 & C25 stay in retention band -> 27 members.
    w6 = _utc_ms(2024, 2, 12, 0)
    w6_members = set(band_res.members_at(w6))
    assert len(w6_members) == 27
    assert {"C24USDT", "C25USDT", "C26USDT", "C27USDT"}.issubset(w6_members)

    # Across oscillation weeks W7..W9, rank persistence keeps C24..C27 with zero exits.
    w7, w8, w9 = _utc_ms(2024, 2, 19, 0), _utc_ms(2024, 2, 26, 0), _utc_ms(2024, 3, 4, 0)
    for boundary in (w7, w8, w9):
        assert {"C24USDT", "C25USDT", "C26USDT", "C27USDT"}.issubset(
            set(band_res.members_at(boundary))
        )

    # By W14 (2024-04-08), C25 collapsed to rank #40 (> 35) and must have exited with rank_exit.
    w14 = _utc_ms(2024, 4, 8, 0)
    assert "C25USDT" not in band_res.members_at(w14)
    c25_exits = [
        ev
        for ev in band_res.events
        if ev.symbol == "C25USDT" and ev.action == "exit" and ev.reason == "rank_exit"
    ]
    assert len(c25_exits) == 1
    assert c25_exits[0].force_flatten is True
    assert c25_exits[0].rank is not None and c25_exits[0].rank > 35

    # W16 (2024-04-22): C25 recovered only to rank #32 (26..35) -> MUST NOT re-enter!
    w16 = _utc_ms(2024, 4, 22, 0)
    assert "C25USDT" not in band_res.members_at(w16)

    # W18 (2024-05-06): C25 surged back into top 25 -> MUST re-enter!
    w18 = _utc_ms(2024, 5, 6, 0)
    assert "C25USDT" in band_res.members_at(w18)

    # Rank persistence dramatically reduces turnover and exit churn vs strict enter=25/exit=25.
    assert isinstance(band_res.summary, UniverseSummary)
    assert all(isinstance(ev, UniverseEvent) for ev in band_res.events)
    assert band_res.summary.total_exits < strict_res.summary.total_exits
    assert band_res.summary.mean_rebalance_turnover < strict_res.summary.mean_rebalance_turnover
    assert band_res.summary.rank_exit_count == 1
    assert band_res.summary.min_member_count == 25
    assert band_res.summary.max_member_count == 27


def test_universe_breaks_equal_volume_ties_deterministically_by_symbol(tmp_path: Path) -> None:
    start_ms = _utc_ms(2024, 1, 1, 0)
    hours = 40 * 24
    # Three contracts with identical 30d quote volume and enter_rank=2 -> AAA & BBB win over CCC.
    bars = {
        sym: _make_bars_frame(sym, start_ms=start_ms, hours=hours, hourly_quote_volumes=1000.0)
        for sym in ("CCCUSDT", "AAAUSDT", "BBBUSDT")
    }
    specs = [_make_contract_spec(sym, onboard_date_ms=start_ms) for sym in bars]
    store = _write_store_fixture(tmp_path / "tie_store", bars_by_symbol=bars, specs=specs)

    res = build_dynamic_universe(
        store,
        UniverseConfig(frequency="weekly", enter_rank=2, exit_rank=2, min_listing_days=30),
    )
    assert res.members_at(_utc_ms(2024, 2, 5, 0)) == ("AAAUSDT", "BBBUSDT")


def test_multi_year_prefix_invariance_with_new_listings_and_delisted_contracts(
    tmp_path: Path,
) -> None:
    """Modifying or truncating any future data > t must never alter Universe state at <= t."""
    # Two full years: 2022-01-01 through 2024-01-01 (730 days = 17,520 hourly bars).
    start_ms = _utc_ms(2022, 1, 1, 0)
    total_hours = 730 * 24

    # Delisted contract active from 2022-01-01 through 2022-09-15 08:00 UTC.
    delist_ms = _utc_ms(2022, 9, 15, 8)
    luna_hours = (delist_ms - start_ms) // HOUR_MS

    # Newly listed contracts in 2023.
    arb_start_ms = _utc_ms(2023, 3, 23, 0)
    arb_hours = (start_ms + total_hours * HOUR_MS - arb_start_ms) // HOUR_MS
    sui_start_ms = _utc_ms(2023, 5, 3, 0)
    sui_hours = (start_ms + total_hours * HOUR_MS - sui_start_ms) // HOUR_MS

    base_bars: dict[str, pd.DataFrame] = {
        "BTCUSDT": _make_bars_frame(
            "BTCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=9000.0
        ),
        "ETHUSDT": _make_bars_frame(
            "ETHUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=8000.0
        ),
        "SOLUSDT": _make_bars_frame(
            "SOLUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=6000.0
        ),
        "BNBUSDT": _make_bars_frame(
            "BNBUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=5000.0
        ),
        "AVAXUSDT": _make_bars_frame(
            "AVAXUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=4000.0
        ),
        "LINKUSDT": _make_bars_frame(
            "LINKUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=3000.0
        ),
        "DOGEUSDT": _make_bars_frame(
            "DOGEUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=1000.0
        ),
        "LUNAUSDT": _make_bars_frame(
            "LUNAUSDT", start_ms=start_ms, hours=luna_hours, hourly_quote_volumes=7000.0
        ),
        "ARBUSDT": _make_bars_frame(
            "ARBUSDT", start_ms=arb_start_ms, hours=arb_hours, hourly_quote_volumes=7500.0
        ),
        "SUIUSDT": _make_bars_frame(
            "SUIUSDT", start_ms=sui_start_ms, hours=sui_hours, hourly_quote_volumes=6500.0
        ),
    }
    base_specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("ETHUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("SOLUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("BNBUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("AVAXUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("LINKUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("DOGEUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec(
            "LUNAUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=delist_ms,
            synced_at_ms=_utc_ms(2026, 1, 1),
        ),
        _make_contract_spec("ARBUSDT", onboard_date_ms=arb_start_ms, synced_at_ms=arb_start_ms),
        _make_contract_spec("SUIUSDT", onboard_date_ms=sui_start_ms, synced_at_ms=sui_start_ms),
    ]
    store_orig = _write_store_fixture(tmp_path / "orig", bars_by_symbol=base_bars, specs=base_specs)

    cfg = UniverseConfig(frequency="monthly", enter_rank=5, exit_rank=6, min_listing_days=30)
    res_orig = build_dynamic_universe(store_orig, cfg)

    # Survivorship-bias check: LUNAUSDT must be a member on 2022-06-01 while actively trading,
    # even though its backfilled metadata carries status="DELISTED".
    early_cutoff_ms = _utc_ms(2022, 6, 1, 0)
    assert "LUNAUSDT" in res_orig.members_at(early_cutoff_ms)
    assert "ARBUSDT" not in res_orig.members_at(early_cutoff_ms)

    # Cutoff t = 2023-06-15 00:00 UTC (mid-month, after LUNA delisted and ARB/SUI listed).
    cutoff_ms = _utc_ms(2023, 6, 15, 0)
    mutated_bars: dict[str, pd.DataFrame] = {}
    for sym, df in base_bars.items():
        copy_df = df.copy()
        future_mask = copy_df["decision_bar_ms"] > cutoff_ms
        if sym == "DOGEUSDT":
            copy_df.loc[future_mask, "quote_volume"] = 1_000_000_000.0
        elif sym == "BTCUSDT":
            copy_df.loc[future_mask, "quote_volume"] = 0.01
        mutated_bars[sym] = copy_df

    # Add a brand-new future contract starting strictly after cutoff_ms.
    future_start_ms = cutoff_ms
    future_hours = (start_ms + total_hours * HOUR_MS - future_start_ms) // HOUR_MS
    mutated_bars["FUTUREUSDT"] = _make_bars_frame(
        "FUTUREUSDT", start_ms=future_start_ms, hours=future_hours, hourly_quote_volumes=1e9
    )
    mutated_specs = [
        *base_specs,
        _make_contract_spec(
            "FUTUREUSDT", onboard_date_ms=future_start_ms, synced_at_ms=future_start_ms
        ),
        # Future metadata mutation at synced_at_ms > cutoff_ms must NOT affect <= cutoff_ms!
        _make_contract_spec(
            "SOLUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=cutoff_ms + 2 * HOUR_MS,
            synced_at_ms=cutoff_ms + HOUR_MS,
        ),
    ]
    store_mutated = _write_store_fixture(
        tmp_path / "mutated", bars_by_symbol=mutated_bars, specs=mutated_specs
    )
    res_mutated = build_dynamic_universe(store_mutated, cfg)

    # Every Decision Bar <= cutoff_ms must have identical tradable Universe members and snapshots.
    common_cols = sorted(base_bars)
    pd.testing.assert_frame_equal(
        res_orig.tradable_mask.loc[:cutoff_ms, common_cols],
        res_mutated.tradable_mask.loc[:cutoff_ms, common_cols],
    )
    pd.testing.assert_frame_equal(
        res_orig.force_flatten_mask.loc[:cutoff_ms, common_cols],
        res_mutated.force_flatten_mask.loc[:cutoff_ms, common_cols],
    )
    assert not bool(res_mutated.tradable_mask.loc[:cutoff_ms, "FUTUREUSDT"].any())
    # Verify the future SOLUSDT metadata mutation DOES take effect after cutoff_ms!
    assert "SOLUSDT" in res_mutated.members_at(cutoff_ms)
    assert "SOLUSDT" not in res_mutated.members_at(cutoff_ms + HOUR_MS)
    assert "SOLUSDT" in res_mutated.force_flatten_at(cutoff_ms + HOUR_MS)
    # Verify LUNAUSDT exited 24h prior to delist_ms (2022-09-14 08:00 UTC).
    assert "LUNAUSDT" in res_orig.members_at(delist_ms - 25 * HOUR_MS)
    assert "LUNAUSDT" not in res_orig.members_at(delist_ms - 24 * HOUR_MS)
    assert "LUNAUSDT" in res_orig.force_flatten_at(delist_ms - 24 * HOUR_MS)
    assert [s for s in res_orig.snapshots if s.decision_bar_ms <= cutoff_ms] == [
        s for s in res_mutated.snapshots if s.decision_bar_ms <= cutoff_ms
    ]
    assert [e for e in res_orig.events if e.decision_bar_ms <= cutoff_ms] == [
        e for e in res_mutated.events if e.decision_bar_ms <= cutoff_ms
    ]

    # Truncated store containing ONLY history <= early_cutoff_ms (where LUNA is still TRADING)
    # must match the full 2-year store identically for every bar <= early_cutoff_ms.
    trunc_bars = {
        sym: df.loc[df["decision_bar_ms"] <= early_cutoff_ms].reset_index(drop=True)
        for sym, df in base_bars.items()
        if not df.loc[df["decision_bar_ms"] <= early_cutoff_ms].empty
    }
    trunc_specs = [
        _make_contract_spec(sym, onboard_date_ms=start_ms, synced_at_ms=early_cutoff_ms)
        for sym in trunc_bars
    ]
    store_trunc = _write_store_fixture(
        tmp_path / "truncated", bars_by_symbol=trunc_bars, specs=trunc_specs
    )
    res_trunc = build_dynamic_universe(store_trunc, cfg)
    trunc_cols = sorted(trunc_bars)
    pd.testing.assert_frame_equal(
        res_orig.tradable_mask.loc[:early_cutoff_ms, trunc_cols],
        res_trunc.tradable_mask.loc[:early_cutoff_ms, trunc_cols],
    )

    # Sliced query [2023-01-01, 2023-07-01] must preserve rank-persistence warmup from 2022 history.
    slice_start = datetime(2023, 1, 1, 0, 0, tzinfo=UTC)
    slice_end = datetime(2023, 7, 1, 0, 0, tzinfo=UTC)
    res_sliced = build_dynamic_universe(store_orig, cfg, start_utc=slice_start, end_utc=slice_end)
    s_ms, e_ms = _utc_ms(2023, 1, 1, 0), _utc_ms(2023, 7, 1, 0)
    pd.testing.assert_frame_equal(
        res_orig.tradable_mask.loc[s_ms:e_ms, common_cols],
        res_sliced.tradable_mask.loc[s_ms:e_ms, common_cols],
    )
    assert res_sliced.snapshots == tuple(
        s for s in res_orig.snapshots if s_ms <= s.decision_bar_ms <= e_ms
    )


def test_forced_flatten_flags_rank_exit_impending_delisting_status_flip_and_trading_halt(
    tmp_path: Path,
) -> None:
    """Verify explicit force_flatten_mask & events for all exit and delisting paths."""
    # 2024-01-01 (Monday) through 2024-02-26 (Monday): 56 days = 8 weeks.
    # Rebalance Mondays after 30d warmup:
    #   W5 = 2024-02-05 (day 35)
    #   W6 = 2024-02-12 (day 42)
    #   W7 = 2024-02-19 (day 49)
    #   W8 = 2024-02-26 (day 56)
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_hours = 56 * 24

    # LUNAUSDT delists Thursday 2024-02-15 10:00 UTC (mid-week, non-4h boundary).
    luna_delist_ms = _utc_ms(2024, 2, 15, 10)
    luna_hours = (luna_delist_ms - start_ms) // HOUR_MS

    # HALTUSDT has no scheduled delisting, but bars unexpectedly stop after 2024-02-16 05:00 UTC.
    halt_last_bar_ms = _utc_ms(2024, 2, 16, 5)
    halt_hours = (halt_last_bar_ms - start_ms) // HOUR_MS

    # DROPUSDT ranks #7 at W5 (Feb 5: 19d*6800 + 11d*10 > BACK1 30d*4000) -> enters,
    # then drops to rank #10 (> exit_rank=8) by W6 (Feb 12) -> exits.
    drop_qv = np.full(total_hours, 6800.0, dtype=np.float64)
    drop_qv[24 * 24 :] = 10.0

    # LOWDELISTUSDT never qualifies for Universe (lowest volume), delists 2024-02-15 10:00 UTC.
    low_delist_ms = _utc_ms(2024, 2, 15, 10)
    low_delist_hours = (low_delist_ms - start_ms) // HOUR_MS

    # SETTLEUSDT gets a live versioned metadata update at 2024-02-16 14:00 UTC
    # setting status=SETTLING with delivery_date_ms = 2024-02-17 00:00 UTC (10h later).
    settle_flip_ms = _utc_ms(2024, 2, 16, 14)
    settle_delist_ms = _utc_ms(2024, 2, 17, 0)

    bars: dict[str, pd.DataFrame] = {
        "BTCUSDT": _make_bars_frame(
            "BTCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=9000.0
        ),
        "ETHUSDT": _make_bars_frame(
            "ETHUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=8500.0
        ),
        "SOLUSDT": _make_bars_frame(
            "SOLUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=8000.0
        ),
        "LUNAUSDT": _make_bars_frame(
            "LUNAUSDT", start_ms=start_ms, hours=luna_hours, hourly_quote_volumes=7500.0
        ),
        "HALTUSDT": _make_bars_frame(
            "HALTUSDT", start_ms=start_ms, hours=halt_hours, hourly_quote_volumes=7200.0
        ),
        "SETTLEUSDT": _make_bars_frame(
            "SETTLEUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=7100.0
        ),
        "DROPUSDT": _make_bars_frame(
            "DROPUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=drop_qv
        ),
        "BACK1USDT": _make_bars_frame(
            "BACK1USDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=4000.0
        ),
        "BACK2USDT": _make_bars_frame(
            "BACK2USDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=3500.0
        ),
        "BACK3USDT": _make_bars_frame(
            "BACK3USDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=3000.0
        ),
        "LOWDELISTUSDT": _make_bars_frame(
            "LOWDELISTUSDT", start_ms=start_ms, hours=low_delist_hours, hourly_quote_volumes=500.0
        ),
    }
    specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("ETHUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("SOLUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec(
            "LUNAUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=luna_delist_ms,
            synced_at_ms=_utc_ms(2026, 1, 1),
        ),
        _make_contract_spec("HALTUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("SETTLEUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec(
            "SETTLEUSDT",
            status="SETTLING",
            onboard_date_ms=start_ms,
            delivery_date_ms=settle_delist_ms,
            synced_at_ms=settle_flip_ms,
        ),
        _make_contract_spec("DROPUSDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("BACK1USDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("BACK2USDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec("BACK3USDT", onboard_date_ms=start_ms, synced_at_ms=start_ms),
        _make_contract_spec(
            "LOWDELISTUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=low_delist_ms,
            synced_at_ms=_utc_ms(2026, 1, 1),
        ),
    ]
    store = _write_store_fixture(tmp_path / "delist_store", bars_by_symbol=bars, specs=specs)

    res = build_dynamic_universe(
        store,
        UniverseConfig(
            frequency="weekly",
            enter_rank=7,
            exit_rank=8,
            min_listing_days=30,
            delisting_lead_hours=24,
        ),
    )

    # Global invariant: tradable_mask and force_flatten_mask are strictly mutually exclusive.
    assert not bool((res.tradable_mask & res.force_flatten_mask).any().any())

    # 1) DROPUSDT enters at W5 (Feb 5) and exits via rank_exit at W6 (Feb 12).
    w5 = _utc_ms(2024, 2, 5, 0)
    w6 = _utc_ms(2024, 2, 12, 0)
    assert "DROPUSDT" in res.members_at(w5)
    assert bool(res.tradable_mask.loc[w6 - HOUR_MS, "DROPUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[w6 - HOUR_MS, "DROPUSDT"]) is False
    assert bool(res.tradable_mask.loc[w6, "DROPUSDT"]) is False
    assert bool(res.force_flatten_mask.loc[w6, "DROPUSDT"]) is True
    assert "DROPUSDT" in res.force_flatten_at(w6)
    assert bool(res.force_flatten_mask.loc[w6 + HOUR_MS, "DROPUSDT"]) is False

    # 2) LUNAUSDT evicted 24h before luna_delist_ms (Feb 14 10:00 UTC) with force_flatten active
    #    across [T_notice, luna_delist_ms] so 1h/4h/8h portfolios all catch it cleanly.
    luna_notice_ms = luna_delist_ms - 24 * HOUR_MS
    assert bool(res.tradable_mask.loc[luna_notice_ms - HOUR_MS, "LUNAUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[luna_notice_ms - HOUR_MS, "LUNAUSDT"]) is False
    assert bool(res.tradable_mask.loc[luna_notice_ms, "LUNAUSDT"]) is False
    assert bool(res.force_flatten_mask.loc[luna_notice_ms, "LUNAUSDT"]) is True
    # Next 4h boundary (Feb 14 12:00 UTC) still carries force_flatten=True!
    assert bool(res.force_flatten_mask.loc[_utc_ms(2024, 2, 14, 12), "LUNAUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[luna_delist_ms, "LUNAUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[luna_delist_ms + HOUR_MS, "LUNAUSDT"]) is False

    luna_exits = [ev for ev in res.events if ev.symbol == "LUNAUSDT" and ev.action == "exit"]
    assert len(luna_exits) == 1
    assert luna_exits[0].decision_bar_ms == luna_notice_ms
    assert luna_exits[0].reason == "impending_delisting"
    assert luna_exits[0].force_flatten is True
    assert luna_exits[0].delivery_date_ms == luna_delist_ms

    # LOWDELISTUSDT was never in Universe -> zero spurious force_flatten flags or exit events.
    assert not bool(res.force_flatten_mask["LOWDELISTUSDT"].any())
    assert [ev for ev in res.events if ev.symbol == "LOWDELISTUSDT"] == []

    # 3) HALTUSDT halts unexpectedly after Feb 16 05:00 UTC (no lookahead at 05:00; exits 06:00).
    #    force_flatten stays True through the next 4h/8h Decision Bar (08:00), clearing at 09:00.
    assert bool(res.tradable_mask.loc[halt_last_bar_ms, "HALTUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[halt_last_bar_ms, "HALTUSDT"]) is False
    halt_detect_ms = halt_last_bar_ms + HOUR_MS
    assert bool(res.tradable_mask.loc[halt_detect_ms, "HALTUSDT"]) is False
    assert bool(res.force_flatten_mask.loc[halt_detect_ms, "HALTUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[_utc_ms(2024, 2, 16, 8), "HALTUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[_utc_ms(2024, 2, 16, 9), "HALTUSDT"]) is False
    halt_exits = [ev for ev in res.events if ev.symbol == "HALTUSDT" and ev.action == "exit"]
    assert len(halt_exits) == 1
    assert halt_exits[0].decision_bar_ms == halt_detect_ms
    assert halt_exits[0].reason == "trading_halt"
    assert halt_exits[0].force_flatten is True

    # Verify next rebalance snapshot (W7 = Feb 19) reconciles mid-period exits with turnover.
    w7_snap = next(s for s in res.snapshots if s.decision_bar_ms == _utc_ms(2024, 2, 19, 0))
    assert set(w7_snap.mid_period_exited) == {"LUNAUSDT", "HALTUSDT", "SETTLEUSDT"}
    assert w7_snap.turnover > 0.0

    # 4) SETTLEUSDT flips status to SETTLING at settle_flip_ms (Feb 16 14:00 UTC).
    assert bool(res.tradable_mask.loc[settle_flip_ms - HOUR_MS, "SETTLEUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[settle_flip_ms - HOUR_MS, "SETTLEUSDT"]) is False
    assert bool(res.tradable_mask.loc[settle_flip_ms, "SETTLEUSDT"]) is False
    assert bool(res.force_flatten_mask.loc[settle_flip_ms, "SETTLEUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[settle_delist_ms, "SETTLEUSDT"]) is True
    assert bool(res.force_flatten_mask.loc[settle_delist_ms + HOUR_MS, "SETTLEUSDT"]) is False
    settle_exits = [ev for ev in res.events if ev.symbol == "SETTLEUSDT" and ev.action == "exit"]
    assert len(settle_exits) == 1
    assert settle_exits[0].decision_bar_ms == settle_flip_ms
    assert settle_exits[0].reason == "impending_delisting"

    # Summary event breakdown matches exact counts.
    assert res.summary.rank_exit_count == 1
    assert res.summary.delisting_exit_count == 2  # LUNAUSDT + SETTLEUSDT
    assert res.summary.halt_exit_count == 1  # HALTUSDT
    assert res.summary.force_flatten_event_count == 4


def _cli_test_context() -> RuntimeContext:
    return RuntimeContext(
        clock=ManualClock(datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
        http=InMemoryHttpTransport(
            lambda req: HttpResponse(status_code=200, headers={}, body=b"{}", url=req.url)
        ),
    )


def test_cli_data_universe_outputs_json_text_and_exports_artifacts(tmp_path: Path) -> None:
    """End-to-end CLI test for querying and exporting Universe schedule, turnover, and events."""
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_hours = 60 * 24
    delist_ms = _utc_ms(2024, 2, 20, 8)
    luna_hours = (delist_ms - start_ms) // HOUR_MS

    bars = {
        "BTCUSDT": _make_bars_frame(
            "BTCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=9000.0
        ),
        "ETHUSDT": _make_bars_frame(
            "ETHUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=8000.0
        ),
        "LUNAUSDT": _make_bars_frame(
            "LUNAUSDT", start_ms=start_ms, hours=luna_hours, hourly_quote_volumes=7000.0
        ),
        "USDCUSDT": _make_bars_frame(
            "USDCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=99_000.0
        ),
    }
    specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms),
        _make_contract_spec("ETHUSDT", onboard_date_ms=start_ms),
        _make_contract_spec(
            "LUNAUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=delist_ms,
            synced_at_ms=_utc_ms(2026, 1, 1),
        ),
        _make_contract_spec("USDCUSDT", base_asset="USDC", onboard_date_ms=start_ms),
    ]
    store_dir = tmp_path / "cli_store"
    _write_store_fixture(store_dir, bars_by_symbol=bars, specs=specs)

    export_dir = tmp_path / "universe_export"
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            "data",
            "universe",
            "--store",
            str(store_dir),
            "--start",
            "2024-02-01",
            "--end",
            "2024-02-26",
            "--frequency",
            "weekly",
            "--enter-rank",
            "25",
            "--exit-rank",
            "35",
            "--min-listing-days",
            "30",
            "--export-dir",
            str(export_dir),
            "--json",
        ],
        context=_cli_test_context(),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0, stderr.getvalue()
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["summary"]["frequency"] == "weekly"
    assert payload["summary"]["delisting_exit_count"] == 1
    assert payload["summary"]["force_flatten_event_count"] == 1
    assert payload["excluded_contracts"] == {"USDCUSDT": "stablecoin"}
    assert len(payload["snapshots"]) == 4  # Feb 5, Feb 12, Feb 19, Feb 26
    assert payload["snapshots"][0]["members"] == ["BTCUSDT", "ETHUSDT", "LUNAUSDT"]
    assert payload["snapshots"][-1]["members"] == ["BTCUSDT", "ETHUSDT"]
    assert any(
        ev["symbol"] == "LUNAUSDT"
        and ev["reason"] == "impending_delisting"
        and ev["force_flatten"] is True
        for ev in payload["events"]
    )

    # Verify exported Parquet and JSON files on disk.
    for filename in (
        "tradable_mask.parquet",
        "force_flatten_mask.parquet",
        "schedule.parquet",
        "events.parquet",
        "summary.json",
    ):
        assert (export_dir / filename).is_file()

    tradable_df = pq.read_table(export_dir / "tradable_mask.parquet").to_pandas()
    flatten_df = pq.read_table(export_dir / "force_flatten_mask.parquet").to_pandas()
    events_df = pq.read_table(export_dir / "events.parquet").to_pandas()
    assert "decision_bar_ms" in tradable_df.columns
    assert not bool(tradable_df["USDCUSDT"].any())
    assert bool(flatten_df["LUNAUSDT"].any())
    assert (events_df["reason"] == "impending_delisting").sum() == 1

    # Verify human-readable text output mode as well.
    text_out = io.StringIO()
    text_err = io.StringIO()
    text_exit = run_cli(
        [
            "data",
            "universe",
            "--store",
            str(store_dir),
            "--start",
            "2024-02-01",
            "--end",
            "2024-02-26",
        ],
        context=_cli_test_context(),
        stdout=text_out,
        stderr=text_err,
    )
    assert text_exit == 0, text_err.getvalue()
    text = text_out.getvalue()
    assert "Universe summary" in text
    assert "turnover" in text.lower()
    assert "LUNAUSDT" in text
    assert "impending_delisting" in text


def test_cli_data_universe_reports_clean_error_on_empty_store_or_invalid_args(
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "missing_store"
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(
        ["data", "universe", "--store", str(empty_dir)],
        context=_cli_test_context(),
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 1
    assert "Universe query failed" in stderr.getvalue()

    bad_out = io.StringIO()
    bad_err = io.StringIO()
    bad_code = run_cli(
        [
            "data",
            "universe",
            "--store",
            str(empty_dir),
            "--enter-rank",
            "40",
            "--exit-rank",
            "20",
        ],
        context=_cli_test_context(),
        stdout=bad_out,
        stderr=bad_err,
    )
    assert bad_code == 1
    assert "exit_rank" in bad_err.getvalue()


def test_cli_data_universe_reports_active_composition_for_interval_without_rebalance_boundary(
    tmp_path: Path,
) -> None:
    """Querying an arbitrary mid-week interval with no rebalance boundary reports active members."""
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_hours = 45 * 24
    # Create 10 eligible contracts to also verify CLI output does not truncate past 8 symbols.
    bars = {
        f"M{i:02d}USDT": _make_bars_frame(
            f"M{i:02d}USDT",
            start_ms=start_ms,
            hours=total_hours,
            hourly_quote_volumes=float(2000 - i * 100),
        )
        for i in range(1, 11)
    }
    specs = [_make_contract_spec(sym, onboard_date_ms=start_ms) for sym in bars]
    store_dir = tmp_path / "midweek_store"
    _write_store_fixture(store_dir, bars_by_symbol=bars, specs=specs)

    # 2024-02-06 (Tue) through 2024-02-10 (Sat) contains ZERO weekly Monday boundaries.
    json_out = io.StringIO()
    json_err = io.StringIO()
    code = run_cli(
        [
            "data",
            "universe",
            "--store",
            str(store_dir),
            "--start",
            "2024-02-06",
            "--end",
            "2024-02-10",
            "--frequency",
            "weekly",
            "--json",
        ],
        context=_cli_test_context(),
        stdout=json_out,
        stderr=json_err,
    )
    assert code == 0, json_err.getvalue()
    payload = json.loads(json_out.getvalue())
    assert payload["snapshots"] == []
    assert payload["summary"]["rebalance_count"] == 0
    assert payload["summary"]["min_member_count"] == 10
    assert payload["summary"]["max_member_count"] == 10
    assert payload["summary"]["mean_member_count"] == 10.0
    assert payload["summary"]["unique_member_count"] == 10
    assert payload["summary"]["initial_members"] == [f"M{i:02d}USDT" for i in range(1, 11)]
    assert payload["summary"]["final_members"] == [f"M{i:02d}USDT" for i in range(1, 11)]

    text_out = io.StringIO()
    text_err = io.StringIO()
    text_code = run_cli(
        [
            "data",
            "universe",
            "--store",
            str(store_dir),
            "--start",
            "2024-02-06",
            "--end",
            "2024-02-10",
            "--frequency",
            "weekly",
        ],
        context=_cli_test_context(),
        stdout=text_out,
        stderr=text_err,
    )
    assert text_code == 0, text_err.getvalue()
    text = text_out.getvalue()
    assert "no rebalance boundary in range" in text
    assert "M10USDT" in text
    assert "members(min/mean/max)=10/10.0/10" in text


def test_zero_lead_delisting_mode_preserves_truncation_invariance_until_final_bar(
    tmp_path: Path,
) -> None:
    """With delisting_lead_hours=0, backfilled delisted metadata never alters bars < delist_ms."""
    start_ms = _utc_ms(2024, 1, 1, 0)
    total_hours = 50 * 24
    delist_ms = _utc_ms(2024, 2, 15, 8)
    luna_hours = (delist_ms - start_ms) // HOUR_MS

    full_bars = {
        "BTCUSDT": _make_bars_frame(
            "BTCUSDT", start_ms=start_ms, hours=total_hours, hourly_quote_volumes=5000.0
        ),
        "LUNAUSDT": _make_bars_frame(
            "LUNAUSDT", start_ms=start_ms, hours=luna_hours, hourly_quote_volumes=4000.0
        ),
    }
    full_specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms),
        _make_contract_spec(
            "LUNAUSDT",
            status="DELISTED",
            onboard_date_ms=start_ms,
            delivery_date_ms=delist_ms,
            synced_at_ms=_utc_ms(2026, 1, 1),
        ),
    ]
    full_store = _write_store_fixture(tmp_path / "full", bars_by_symbol=full_bars, specs=full_specs)

    cutoff_ms = delist_ms - 6 * HOUR_MS  # Strictly inside what would be a 24h lead window.
    trunc_bars = {
        sym: df.loc[df["decision_bar_ms"] <= cutoff_ms].reset_index(drop=True)
        for sym, df in full_bars.items()
    }
    trunc_specs = [
        _make_contract_spec("BTCUSDT", onboard_date_ms=start_ms, synced_at_ms=cutoff_ms),
        _make_contract_spec("LUNAUSDT", onboard_date_ms=start_ms, synced_at_ms=cutoff_ms),
    ]
    trunc_store = _write_store_fixture(
        tmp_path / "trunc", bars_by_symbol=trunc_bars, specs=trunc_specs
    )

    cfg = UniverseConfig(frequency="weekly", min_listing_days=30, delisting_lead_hours=0)
    res_full = build_dynamic_universe(full_store, cfg)
    res_trunc = build_dynamic_universe(trunc_store, cfg)

    pd.testing.assert_frame_equal(
        res_full.tradable_mask.loc[:cutoff_ms],
        res_trunc.tradable_mask.loc[:cutoff_ms],
    )
    assert bool(res_full.tradable_mask.loc[delist_ms - HOUR_MS, "LUNAUSDT"]) is True
    assert bool(res_full.tradable_mask.loc[delist_ms, "LUNAUSDT"]) is False
    assert bool(res_full.force_flatten_mask.loc[delist_ms, "LUNAUSDT"]) is True
