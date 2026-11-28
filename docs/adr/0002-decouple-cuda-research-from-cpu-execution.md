---
status: accepted
---

# Decouple CUDA research tooling from the pure-CPU execution runtime

Offline factor discovery and batch evaluation run on local NVIDIA CUDA hardware (Windows + RTX 5060 Ti) via an optional `[research]` dependency extra, while the core data, factor evaluation, portfolio risk, and execution packages have zero PyTorch/CUDA dependency and run purely on CPU across Windows and Linux/Docker.

## Consequences

- Live and Dry-Run runners deploy cleanly onto lightweight, low-latency overseas Linux VPS instances for 7×24 operation without GPU drivers or multi-gigabyte CUDA libraries.
- Every causal factor operator must provide exact numerical parity between the pure-CPU runtime evaluator and the optional CUDA batch evaluator so offline research and live inference cannot diverge.
