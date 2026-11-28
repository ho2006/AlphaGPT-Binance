---
status: accepted
---

# Use deterministic causal AST and GPU evolutionary search instead of LLM APIs for factor discovery

Despite the repository name `AlphaGPT-Binance`, automated `Factor` discovery uses a constrained, strictly causal Abstract Syntax Tree (AST) grammar evaluated in batch on local CUDA hardware via seeded genetic programming and systematic search, rather than invoking external Large Language Model APIs.

## Considered Options

- **LLM-driven factor generation loop**: Rejected because external LLM calls introduce nondeterminism, API cost/latency, uncontrolled syntax drift, and subtle lookahead leakage without solving the underlying statistical multiple-testing problem.
- **Deterministic causal AST grammar + CUDA evolutionary search (Chosen)**: Guarantees causal-by-construction expressions (tree depth capped at 3, allowlisted causal time-series and cross-sectional operators), deterministic seed reproducibility, high local GPU throughput on RTX 5060 Ti, and strict single-factor gating before entering the `Factor Portfolio`.

## Consequences

- Every discovered `Factor` is human-readable, serializable, versionable, and mechanically verified for CPU/CUDA numerical parity and prefix invariance.
- Future LLM-assisted ideation remains optional outside the core deterministic discovery loop, provided any proposed formula compiles into the same causal AST grammar and passes the same validation gates.
