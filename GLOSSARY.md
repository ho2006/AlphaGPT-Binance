# AlphaGPT-Binance

Binance USDT-margined (USD-M) perpetual futures factor research, validation, and execution system.

## Language

### Market & Data

**Universe**:
The time-varying set of liquid Binance USD-M perpetual futures contracts eligible for signal evaluation and trading at a given Decision Bar, selected strictly from information available before that bar.
_Avoid_: Symbol list, coin list, watchlist, fixed basket

**Decision Bar**:
A closed UTC bar boundary at which Factors are evaluated and target exposures are determined, strictly prior to order execution on the next interval.
_Avoid_: Tick, candle, step, timestamp

**Funding Settlement**:
The periodic peer-to-peer cash flow exchanged between long and short perpetual contract holders at scheduled UTC settlement times based on the funding rate and mark price.
_Avoid_: Interest, carry fee, financing cost

### Modeling & Validation

**Factor**:
A causal, human-readable mathematical expression that maps historical contract market data to a per-contract numeric signal at each Decision Bar.
_Avoid_: Feature, indicator, neural embedding, alpha model

**Factor Portfolio**:
An interpretable, weighted combination of selected Factors that produces a composite conviction score per contract, where each Factor's marginal contribution is attributable.
_Avoid_: Ensemble, black-box model, strategy

**Purged Walk-Forward**:
Sequential out-of-sample evaluation across rolling time windows where all factor discovery, scaling, and portfolio weights are refit strictly on prior data separated by a label purge and embargo gap, compounding equity continuously across window transitions including switching costs.
_Avoid_: Backtest, cross-validation, train-test split, rolling backtest

**Baseline Suite**:
The fixed set of simple, reproducible benchmark strategies (buy-and-hold BTC, equal-weight funding carry, cross-sectional momentum, and equal-weight seed factors) against which any candidate Factor Portfolio must prove net out-of-sample alpha.
_Avoid_: Benchmark, control group, naive strategy

**Sealed Holdout**:
The untouched, most-recent historical evaluation window reserved for a single final validation run only after all factor discovery rules, model choices, and Risk Envelope settings are locked.
_Avoid_: Test set, exploration set, OOS split

### Risk & Portfolio Construction

**Risk Envelope**:
The hard pre-trade and portfolio-level constraints—such as leverage cap, volatility target, drawdown brake, and liquidation buffer—within which a Factor Portfolio allocates capital.
_Avoid_: Penalty, soft constraint, reward shaping

**Net Exposure**:
The signed sum of long minus short contract notional values divided by account equity, measuring directional market beta.
_Avoid_: Bias, tilt, directional exposure

**Gross Leverage**:
The sum of absolute long and short contract notional values divided by account equity.
_Avoid_: Leverage, exposure, utilization

**No-Trade Band**:
The minimum deadband between a contract's current exposure and its target exposure below which rebalancing orders are suppressed to control turnover and fee drag.
_Avoid_: Buffer, hysteresis, deadzone, threshold

### Execution

**Broker**:
The unified domain boundary responsible for translating target exposures into orders, recording fills, settling funding, and reconciling account state identically across historical replay, Dry-Run Mode, and Live Mode.
_Avoid_: Adapter, client, exchange wrapper, OMS

**Dry-Run Mode**:
Forward execution driven by live Binance Mainnet public market feeds that routes orders to a local simulated ledger rather than authenticated exchange endpoints.
_Avoid_: Paper trading, testnet, shadow trading, simulation

**Canary Mode**:
Minimal-notional authenticated live execution (or an exchange testnet contract smoke run) used solely to verify API signing, exchange filters, and order-state reconciliation before full capital deployment.
_Avoid_: Smoke test, staging, soft launch

**Live Mode**:
Authenticated Binance Mainnet execution managing real capital within the active Risk Envelope.
_Avoid_: Production, real trading

**Kill-Switch**:
The automated safety circuit breaker that halts trading (and optionally flattens open positions) upon hard drawdown breaches, stale market feeds, repeated order failures, or exchange reconciliation mismatches.
_Avoid_: Stop loss, panic button, emergency exit
