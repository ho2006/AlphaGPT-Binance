# Coding Standards

Judgement-call standards enforced during `/code-review`. Mechanical rules (formatting, imports, strict typing, zero `torch` outside `[research]`, acyclic module layers, `[research]` extra parity) are enforced automatically by `ruff`, `mypy`, `pytest`, and CI.

## Testing at Outer Seams

- Inject or monkeypatch only at the repository's outer seams (`Clock`, `HttpTransport`, `Broker`, or Python stdlib boundaries such as `importlib.util.find_spec`). Flag any test that mocks internal collaborators or private `_helper` functions.
- Every non-CUDA test must pass identically in both a pure-CPU `.venv` (`pip install -e ".[dev]"`) and a CUDA research `.venv` (`pip install -e ".[research,dev]"`). Avoid asserting host-dependent optional package presence without isolating the seam.
- Local loopback HTTP tests using `HttpxTransport` must pass `trust_env=False` so host proxy settings never hijack `127.0.0.1`.

## Canonical Domain Vocabulary

- User-facing copy—CLI help text, error messages, reports, docstrings, and test names—must use the canonical terms defined in `GLOSSARY.md` and omit every listed `_Avoid_` synonym.
- Standard low-level software terminology (such as `adapter` or `timestamp`) is acceptable strictly inside transport/clock plumbing under `src/alphagpt_binance/runtime/` when referring to OS or HTTP concepts rather than `Broker` or `Decision Bar`.

## Packaging & Official Upstream Sources

- All installation commands, CI workflows, and missing-dependency error messages must reference official upstream sources only (default PyPI and official PyTorch CUDA wheel indexes `https://download.pytorch.org/whl/cu128` / `cu130`). Flag any third-party mirror URL or reintroduced `requirements*.txt` file.
- Any Windows `[research]` installation hint must explicitly instruct installing a CUDA-enabled PyTorch wheel before `pip install -e ".[research]"` so default PyPI does not silently install CPU-only PyTorch.
