"""Verification of pure-CPU packaging, Python 3.13 lock, gitignore, and repo cleanup."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

NON_RESEARCH_MODULES = (
    "alphagpt_binance",
    "alphagpt_binance.runtime",
    "alphagpt_binance.runtime.clock",
    "alphagpt_binance.runtime.http",
    "alphagpt_binance.data",
    "alphagpt_binance.factors",
    "alphagpt_binance.portfolio",
    "alphagpt_binance.execution",
    "alphagpt_binance.cli",
    "alphagpt_binance.cli.main",
)


def test_non_research_modules_import_cleanly_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Block torch explicitly to guarantee pure-CPU importability even if torch is ever installed.
    monkeypatch.setitem(sys.modules, "torch", None)

    for module_name in NON_RESEARCH_MODULES:
        module = importlib.import_module(module_name)
        assert module is not None

    assert sys.modules.get("torch") is None


def test_research_module_gates_optional_cuda_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    research = importlib.import_module("alphagpt_binance.research")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )

    assert research.research_dependencies_available() is False
    assert research.missing_research_dependencies() == ("scipy", "sklearn")

    with pytest.raises(RuntimeError, match=r"\[research\]"):
        research.require_research_dependencies()


def test_pyproject_locks_python_313_and_separates_cpu_core_from_research_extra() -> None:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest["project"]

    assert project["requires-python"] == ">=3.13,<3.14"

    core_deps = [dep.lower() for dep in project["dependencies"]]
    for forbidden in ("torch", "duckdb", "nautilus", "streamlit", "altair"):
        assert not any(forbidden in dep for dep in core_deps), f"Forbidden core dep: {forbidden}"

    optional = project["optional-dependencies"]
    assert any(dep.lower().startswith("torch") for dep in optional["research"])
    dev_deps = [dep.lower() for dep in optional["dev"]]
    for required_dev in ("pytest", "ruff", "mypy"):
        assert any(dep.startswith(required_dev) for dep in dev_deps)

    assert "alphagpt" in project["scripts"]
    assert "alphagpt-binance" in project["scripts"]


def test_repo_cleanup_removed_legacy_tracks_and_kept_domain_docs() -> None:
    legacy_paths = (
        ".archify",
        ".impeccable",
        ".streamlit",
        "dashboard",
        "data_pipeline",
        "DESIGN.md",
        "execution",
        "model_core",
        "PRODUCT.md",
        "requirements.txt",
        "requirements-execution.txt",
        "requirements-optional.txt",
        "research",
    )
    for rel_path in legacy_paths:
        assert not (REPO_ROOT / rel_path).exists(), f"Legacy path still present: {rel_path}"

    required_docs = (
        "AGENTS.md",
        "GLOSSARY.md",
        "docs/adr/0001-usdm-only-interpretable-factors.md",
        "docs/adr/0002-decouple-cuda-research-from-cpu-execution.md",
        "docs/adr/0003-replace-nautilus-with-unified-broker.md",
        "docs/adr/0004-deterministic-ast-gp-over-llm-discovery.md",
        "docs/adr/0005-market-order-atomic-rebalance-and-dedicated-account.md",
    )
    for rel_path in required_docs:
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required domain doc: {rel_path}"
        assert path.stat().st_size > 0


def test_gitignore_excludes_local_data_runtime_and_artifacts_without_ignoring_package_source() -> (
    None
):
    ignored_paths = [
        "data/klines/BTCUSDT.parquet",
        ".runtime/ledger.sqlite3",
        "state/dry_run.db",
        "artifacts/exp_001/report.md",
        "outputs/backtest.parquet",
        "runs/wf_001/metrics.json",
    ]
    for path in ignored_paths:
        result = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=REPO_ROOT,
            check=False,
        )
        assert result.returncode == 0, f"Expected git to ignore {path}"

    tracked_source_paths = [
        "src/alphagpt_binance/data/__init__.py",
        "src/alphagpt_binance/research/__init__.py",
    ]
    for path in tracked_source_paths:
        result = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=REPO_ROOT,
            check=False,
        )
        assert result.returncode == 1, f"Package source path must NOT be ignored: {path}"
