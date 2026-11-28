"""Optional CUDA research workflows, Purged Walk-Forward, and Factor discovery."""

from __future__ import annotations

import importlib.util

__all__ = [
    "require_research_dependencies",
    "research_dependencies_available",
]


def research_dependencies_available() -> bool:
    """Return True when the optional PyTorch research extra is installed."""
    return importlib.util.find_spec("torch") is not None


def require_research_dependencies() -> None:
    """Ensure optional CUDA/PyTorch research dependencies are installed before running research."""
    if not research_dependencies_available():
        raise RuntimeError(
            "Optional [research] dependencies (including PyTorch) are not installed. "
            "Install them with: pip install -e '.[research]'"
        )
