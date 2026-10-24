import argparse
import json
import math
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import pandas as pd
from nautilus_trader.adapters.binance import BinanceDataClientConfig, BinanceExecClientConfig
from nautilus_trader.adapters.binance.common.enums import BinanceAccountType, BinanceEnvironment
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.modules import SimulationModule
from nautilus_trader.config import BacktestEngineConfig, InstrumentProviderConfig, LoggingConfig, SimulationModuleConfig, StrategyConfig, TradingNodeConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import TradeTick
from nautilus_trader.model.enums import AccountType, AggressorSide, OmsType, OrderSide
from nautilus_trader.model.identifiers import InstrumentId, Symbol, TradeId, TraderId, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from model_core.config import ROOT, SYMBOLS
from model_core.daily import save_json
from model_core.futures import load_futures


def instrument(specification):
    filters = {value["filterType"]: value for value in specification["filters"]}
    tick = Decimal(filters["PRICE_FILTER"]["tickSize"]).normalize()
    step = Decimal(filters["LOT_SIZE"]["stepSize"]).normalize()
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(specification["symbol"] + "-PERP.BINANCE"), raw_symbol=Symbol(specification["symbol"]),
        base_currency=Currency.from_str(specification["baseAsset"]), quote_currency=USDT, settlement_currency=USDT, is_inverse=False,
        price_precision=max(0, -tick.as_tuple().exponent), size_precision=max(0, -step.as_tuple().exponent),
        price_increment=Price.from_str(format(tick, "f")), size_increment=Quantity.from_str(format(step, "f")),
        min_quantity=Quantity.from_str(filters["LOT_SIZE"]["minQty"]), max_quantity=Quantity.from_str(filters["LOT_SIZE"]["maxQty"]),
        min_notional=Money(filters.get("MIN_NOTIONAL", {}).get("notional", "5"), USDT), margin_init=Decimal("1"), margin_maint=Decimal("0.01"),
        maker_fee=Decimal("0.0007"), taker_fee=Decimal("0.0007"), ts_event=0, ts_init=0,
    )


class TargetConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    max_notional: Decimal = Decimal("2000")


class TargetStrategy(Strategy):
    def __init__(self, config, targets):
        super().__init__(config)
        self.targets = targets
        self.last_price = None
        self.target = Decimal(0)
        self.halted = False
        self.failures = []

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            raise ValueError("Missing futures instrument")
        self.subscribe_trade_ticks(self.config.instrument_id)

    def on_trade_tick(self, tick):
        self.last_price = tick.price.as_decimal()
        if tick.ts_event in self.targets:
            self.target = Decimal(str(self.targets[tick.ts_event]))
        self.reconcile_target()

    def reconcile_target(self):
        if self.halted or self.last_price is None:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id) or self.cache.orders_open(instrument_id=self.config.instrument_id):
            return
        step = self.instrument.size_increment.as_decimal()
        target = (self.target / step).to_integral_value(rounding=ROUND_DOWN) * step
        current = sum((position.signed_decimal_qty() for position in self.cache.positions_open(instrument_id=self.config.instrument_id)), Decimal(0))
        increasing = abs(target) > abs(current) or current * target < 0
        if not target.is_finite() or increasing and abs(target) * self.last_price > self.config.max_notional:
            self.halted = True
            self.failures.append("Target exceeds notional limit or is nonfinite")
            return
        delta = -current if current * target < 0 else target - current
        if abs(delta) < step:
            return
        reducing = current * delta < 0 and abs(delta) <= abs(current)
        if not reducing and abs(delta) * self.last_price < self.instrument.min_notional.as_decimal():
            return
        order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if delta > 0 else OrderSide.SELL, quantity=self.instrument.make_qty(abs(delta)), reduce_only=reducing)
        self.submit_order(order)

    def on_order_rejected(self, event):
        self.halted = True
        self.failures.append(str(event))

    def on_order_denied(self, event):
        self.halted = True
        self.failures.append(str(event))


class FundingModule(SimulationModule):
    def __init__(self, events):
        super().__init__(SimulationModuleConfig())
        self.events = sorted(events)
        self.cursor = 0
        self.total = 0.0

    def pre_process(self, data):
        while self.cursor < len(self.events) and self.events[self.cursor][0] <= data.ts_event:
            _, instrument_id, payment = self.events[self.cursor]
            quantity = sum(position.signed_qty for position in self.exchange.cache.positions_open(instrument_id=instrument_id))
            amount = -quantity * payment
            if amount:
                self.exchange.adjust_account(Money(amount, USDT))
                self.total += amount
            self.cursor += 1

    def process(self, ts_now):
        pass

    def log_diagnostics(self, logger):
        pass

    def reset(self):
        self.cursor = 0
        self.total = 0.0


def testnet_config():
    provider = InstrumentProviderConfig(load_ids=frozenset(InstrumentId.from_str(symbol + "-PERP.BINANCE") for symbol in SYMBOLS))
    return TradingNodeConfig(
        trader_id=TraderId("ALPHAGPT-001"),
        data_clients={"BINANCE": BinanceDataClientConfig(account_type=BinanceAccountType.USDT_FUTURES, environment=BinanceEnvironment.TESTNET, instrument_provider=provider)},
        exec_clients={"BINANCE": BinanceExecClientConfig(account_type=BinanceAccountType.USDT_FUTURES, environment=BinanceEnvironment.TESTNET, instrument_provider=provider, use_reduce_only=True, use_position_ids=False)},
    )


def build_testnet_node(strategies):
    from nautilus_trader.adapters.binance.factories import BinanceLiveDataClientFactory, BinanceLiveExecClientFactory
    from nautilus_trader.live.node import TradingNode

    if not strategies:
        raise ValueError("At least one strategy is required")
    node = TradingNode(config=testnet_config())
    node.add_data_client_factory("BINANCE", BinanceLiveDataClientFactory)
    node.add_exec_client_factory("BINANCE", BinanceLiveExecClientFactory)
    for strategy in strategies:
        node.trader.add_strategy(strategy)
    node.build()
    return node


def replay(directory, targets_path, output):
    if output.exists():
        raise FileExistsError("Use a fresh execution report directory")
    data, arrays = load_futures(directory)
    targets = pd.read_csv(targets_path, parse_dates=["execution_time"])
    if any(not math.isfinite(float(value)) for symbol in SYMBOLS for value in targets[f"{symbol}_quantity"]):
        raise ValueError("Execution targets must be finite")
    targets.index = pd.DatetimeIndex(targets.execution_time)
    expected = data.dates + pd.Timedelta(hours=4)
    indices = expected.get_indexer(targets.index)
    if len(indices) < 2 or (indices < 0).any() or not (indices[1:] - indices[:-1] == 1).all():
        raise ValueError("Targets must align to contiguous futures open timestamps")
    metadata = json.loads((directory / "exchange_info.json").read_text(encoding="utf-8"))
    instruments = [instrument(next(value for value in metadata["symbols"] if value["symbol"] == symbol)) for symbol in SYMBOLS]
    events, ticks, strategies = [], [], []
    for asset, contract in enumerate(instruments):
        values = targets[f"{SYMBOLS[asset]}_quantity"].astype(float)
        schedule = dict(zip((date.value for date in targets.index), values))
        end = targets.index[-1] + pd.Timedelta(hours=4)
        schedule[end.value] = 0
        strategies.append(TargetStrategy(TargetConfig(instrument_id=contract.id), schedule))
        prices = list(arrays[0][indices, asset]) + [arrays[1][indices[-1], asset]]
        dates = list(targets.index) + [end]
        for number, (date, price) in enumerate(zip(dates, prices)):
            for offset in (0, 1, 2):
                timestamp = date.value + offset
                ticks.append(TradeTick(contract.id, contract.make_price(price), contract.make_qty(100), AggressorSide.BUYER, TradeId(f"{asset}-{number}-{offset}"), timestamp, timestamp))
        for row in indices:
            if arrays[2][row, asset]:
                events.append(((expected[row] + pd.Timedelta(hours=4)).value, contract.id, arrays[2][row, asset]))
    module = FundingModule(events)
    engine = BacktestEngine(BacktestEngineConfig(trader_id=TraderId("REPLAY-001"), logging=LoggingConfig(log_level="ERROR")))
    try:
        engine.add_venue(venue=Venue("BINANCE"), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN, base_currency=USDT, starting_balances=[Money(10000, USDT)], default_leverage=Decimal(1), modules=[module], trade_execution=True)
        for contract in instruments:
            engine.add_instrument(contract)
        engine.add_data(sorted(ticks, key=lambda tick: tick.ts_init))
        for strategy in strategies:
            engine.add_strategy(strategy)
        engine.run()
        output.mkdir(parents=True)
        fills = engine.trader.generate_order_fills_report()
        fills.to_csv(output / "fills.csv")
        engine.trader.generate_positions_report().to_csv(output / "positions.csv")
        engine.trader.generate_account_report(Venue("BINANCE")).to_csv(output / "account.csv")
        balance = engine.cache.account_for_venue(Venue("BINANCE")).balance_total(USDT).as_double()
        failures = [failure for strategy in strategies for failure in strategy.failures]
        result = {"engine": "nautilus_trader 1.231.0", "mode": "historical_replay", "fills": len(fills), "final_balance": balance, "net_return": balance / 10000 - 1, "funding_pnl": module.total, "failures": failures, "open_positions": len(engine.cache.positions_open()), "cost_assumption": "7 bp charged as fee including 2 bp slippage proxy", "limitations": "Synthetic open-price ticks, current instrument filters, no order-book or exchange liquidation model"}
        save_json(output / "execution_report.json", result)
        if failures or result["open_positions"]:
            raise RuntimeError("Execution replay failed; inspect execution_report.json")
        print(json.dumps(result), flush=True)
        return result
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    replay(args.data_dir, args.targets, args.output_dir)
