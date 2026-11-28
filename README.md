# AlphaGPT-Binance

Binance USDT-margined (USD-M) perpetual futures interpretable `Factor` research, `Purged Walk-Forward` validation, and unified `Broker` execution system.

All legacy spot code, static spot snapshots, DuckDB `aggTrades` experiments, black-box neural networks, NautilusTrader wrappers, archived experiment folders, and the Streamlit UI were retired on branch `refactor/usdm-v2` (and remain preserved in git history).

## Architecture

The package (`src/alphagpt_binance`) follows an acyclic layered structure with strict pure-CPU isolation outside optional offline research:

| Layer | Module | Responsibility | Runtime |
|---|---|---|---|
| Outer seams | `alphagpt_binance.runtime` | Injectable UTC `Clock` and `HttpTransport` seams | Pure CPU |
| Data | `alphagpt_binance.data` | Survivorship-bias-free USD-M Parquet sync, validation, and dynamic `Universe` | Pure CPU |
| Factors | `alphagpt_binance.factors` | Strictly causal `Factor` AST grammar, seed library, and NumPy evaluator | Pure CPU |
| Portfolio | `alphagpt_binance.portfolio` | Cross-sectional `Factor Portfolio`, `No-Trade Band`, and `Risk Envelope` | Pure CPU |
| Execution | `alphagpt_binance.execution` | Unified `Broker` (`BacktestBroker`, `DryRunBroker`, `BinanceLiveBroker`) and `Kill-Switch` | Pure CPU |
| Research | `alphagpt_binance.research` | Optional CUDA `Factor` discovery, `Purged Walk-Forward`, `Baseline Suite`, and `Sealed Holdout` | Optional CUDA (`[research]`) |
| CLI | `alphagpt_binance.cli` | Unified entry point (`alphagpt` / `alphagpt-binance` / `python -m alphagpt_binance`) | Pure CPU |

Canonical domain terminology is defined in [GLOSSARY.md](GLOSSARY.md), and core architectural decisions live in [docs/adr/](docs/adr/).

## Installation (Python 3.13)

`pyproject.toml` locks Python `>=3.13,<3.14` and separates pure-CPU core dependencies from optional CUDA research tooling (`[research]`) and development tools (`[dev]`).

### Pure-CPU Core + Dev (Windows / Linux)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On Linux/macOS:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

### Optional CUDA Research Extra (Local NVIDIA GPU)

On Windows, default PyPI distributes CPU-only PyTorch wheels. Install the CUDA-enabled PyTorch wheel from the official PyTorch CUDA index first (for example `cu128` or `cu130` for RTX 50-series GPUs), then install the `[research]` extra:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[research,dev]"
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

Local market data caches (`/data/`), runtime SQLite ledgers (`/.runtime/`, `/state/`, `*.sqlite3`), and experiment artifacts (`/artifacts/`, `/outputs/`, `/runs/`) are excluded from version control via `.gitignore`.

## CLI Usage

```powershell
# Version & runtime health check
.\.venv\Scripts\alphagpt.exe --version
.\.venv\Scripts\alphagpt.exe health
.\.venv\Scripts\alphagpt.exe health --json

# Module invocation
.\.venv\Scripts\python.exe -m alphagpt_binance --help
```

Registered command groups:

- `health` — verify pure-CPU runtime readiness, Python version, UTC clock, and `[research]` availability
- `data` — Binance USD-M Parquet market data synchronization and dynamic `Universe` queries (planned in `#3`–`#4`)
- `research` — `Purged Walk-Forward`, `Baseline Suite`, and CUDA symbolic `Factor` discovery (planned in `#7`–`#8`)
- `backtest` — standalone compounding `BacktestBroker` evaluation (planned in `#6`)
- `trade --mode {dry-run,canary,live}` — unified `Broker` execution in `Dry-Run Mode`, `Canary Mode`, or `Live Mode` (planned in `#9`–`#11`)
- `status` — inspect current equity, open positions, `Funding Settlement` ledger, and `Factor` attribution (planned in `#9`)

## Verification

Run the full test suite, strict type checker, and linter in the pure-CPU environment:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m mypy src tests
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m ruff format --check src tests
```
