# Dev Environment

Workspace-specific environment facts and conventions for Windows/Linux runs.

## Python 3.13 & Official Package Sources

- Always invoke `.\.venv\Scripts\python.exe` on Windows (or `.venv/bin/python` on Linux); system `python` on Windows PATH may resolve to Python 3.14, whereas `pyproject.toml` locks `>=3.13,<3.14`.
- Create or rebuild `.venv` on Windows with `py -3.13 -m venv .venv`.
- Maintain all dependencies exclusively in `pyproject.toml` (install via `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`). Use official upstream sources only (default PyPI `pypi.org` and official PyTorch CUDA wheel indexes `https://download.pytorch.org/whl/cu128` or `cu130`); omit mirror flags and keep `requirements*.txt` absent.

## Windows PowerShell 5.1 Shell Idioms

- PowerShell 5.1 does not support `&&`. Chain dependent commands with `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`.
- Parse `gh ... --json` output using `ConvertFrom-Json` instead of double-quoted `--jq` expressions.
- On broad refactors or mass deletions, use `git commit -q` and `git diff --name-status` to keep command output compact.

## Local Loopback HTTP Tests & Proxy

- On Windows hosts with a system HTTP proxy configured, `HttpxTransport()` (`trust_env=True` by default) routes `127.0.0.1` through the proxy. Pass `HttpxTransport(trust_env=False)` inside local loopback tests; retain the default `trust_env=True` for production callers.

## Pre-Agreed TDD Seams (`#1`)

- Tickets labeled `ready-for-agent` under parent `#1` inherit the two pre-agreed outer testing seams from `#1` (`Clock` / `HttpTransport` and unified `Broker`). State the seams being exercised before writing tests and proceed directly into the red → green loop.

## Verification Command

```powershell
.\.venv\Scripts\python.exe -m pytest; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m mypy src tests; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m ruff check src tests; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m ruff format --check src tests; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m pip check
```
