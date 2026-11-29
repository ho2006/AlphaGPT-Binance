"""Optional CUDA research workflows, Purged Walk-Forward, and Factor discovery."""

from __future__ import annotations

import importlib.util

_RESEARCH_MODULES: tuple[str, ...] = ("torch", "scipy", "sklearn")

__all__ = [
    "missing_research_dependencies",
    "require_research_dependencies",
    "research_dependencies_available",
]


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ValueError:
        return False


def missing_research_dependencies() -> tuple[str, ...]:
    """Return optional [research] top-level module names that are not installed."""
    return tuple(name for name in _RESEARCH_MODULES if not _module_available(name))


def research_dependencies_available() -> bool:
    """Return True only when all optional [research] dependencies are installed."""
    return len(missing_research_dependencies()) == 0


def require_research_dependencies() -> None:
    """Ensure optional CUDA/PyTorch research dependencies are installed before running research."""
    missing = missing_research_dependencies()
    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"Optional [research] dependencies are missing ({missing_list}). "
            "On Windows with NVIDIA CUDA, install the matching CUDA PyTorch wheel from "
            "https://download.pytorch.org/whl/cu128 (or cu130) first, then run: "
            "pip install -e '.[research]'"
        )
