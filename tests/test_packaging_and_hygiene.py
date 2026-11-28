"""Verification of pure-CPU packaging, acyclic layers, Python 3.13 lock, gitignore, and cleanup."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import pkgutil
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = REPO_ROOT / "src" / "alphagpt_binance"

# Strict acyclic dependency ranks (ADR-0001, ADR-0002, #1):
# lower layers must never import from higher layers.
LAYER_RANK: dict[str, int] = {
    "runtime": 0,
    "data": 1,
    "factors": 2,
    "portfolio": 3,
    "execution": 4,
    "research": 5,
    "cli": 6,
}

# Mapping from PEP 508 distribution names in pyproject.toml [research] to top-level import names.
_DIST_TO_IMPORT: dict[str, str] = {
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "torch": "torch",
}


def _discover_package_modules() -> list[str]:
    import alphagpt_binance

    modules = ["alphagpt_binance"]
    for info in pkgutil.walk_packages(
        alphagpt_binance.__path__,
        prefix=f"{alphagpt_binance.__name__}.",
    ):
        modules.append(info.name)
    return sorted(modules)


def _is_cuda_optional_module(module_name: str) -> bool:
    return (
        module_name == "alphagpt_binance.research"
        or module_name.startswith("alphagpt_binance.research.")
        or module_name == "alphagpt_binance.factors.cuda"
        or module_name.startswith("alphagpt_binance.factors.cuda.")
    )


def _layer_for_path(py_file: Path) -> str | None:
    rel = py_file.relative_to(PACKAGE_ROOT)
    if len(rel.parts) < 2:
        return None
    top = rel.parts[0]
    return top if top in LAYER_RANK else None


def _resolve_internal_import(current_module: str, node: ast.Import | ast.ImportFrom) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
        return targets

    if node.level == 0:
        if node.module:
            targets.append(node.module)
        return targets

    parts = current_module.split(".")
    base = parts[: -node.level] if node.level <= len(parts) else []
    if node.module:
        targets.append(".".join([*base, node.module]))
    else:
        for alias in node.names:
            targets.append(".".join([*base, alias.name]))
    return targets


def _module_name_for_file(py_file: Path) -> str:
    rel = py_file.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = ["alphagpt_binance", *rel.parts]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def test_all_non_research_modules_import_cleanly_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    discovered = _discover_package_modules()
    non_cuda_modules = [name for name in discovered if not _is_cuda_optional_module(name)]

    expected_roots = {f"alphagpt_binance.{layer}" for layer in LAYER_RANK if layer != "research"}
    assert expected_roots.issubset(set(non_cuda_modules))

    for module_name in non_cuda_modules:
        module = importlib.import_module(module_name)
        assert module is not None

    assert sys.modules.get("torch") is None


def test_package_layers_are_acyclic_and_pure_cpu_layers_never_import_torch() -> None:
    violations: list[str] = []

    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        source_module = _module_name_for_file(py_file)
        source_layer = _layer_for_path(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for imported in _resolve_internal_import(source_module, node):
                if (
                    imported == "torch" or imported.startswith("torch.")
                ) and not _is_cuda_optional_module(source_module):
                    violations.append(f"{source_module} imports forbidden CUDA dep '{imported}'")

                if source_layer is None or not imported.startswith("alphagpt_binance."):
                    continue
                target_parts = imported.split(".")
                if len(target_parts) < 2:
                    continue
                target_layer = target_parts[1]
                if (
                    target_layer in LAYER_RANK
                    and LAYER_RANK[target_layer] > LAYER_RANK[source_layer]
                ):
                    violations.append(
                        f"{source_module} (layer '{source_layer}') imports upward from "
                        f"'{imported}' (layer '{target_layer}')"
                    )

    assert violations == [], "\n".join(violations)


def test_research_module_tracks_exact_pyproject_research_dependencies_and_gates_partial_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared_dists = [
        re.split(r"[<>=!~;\s\[]", spec, maxsplit=1)[0].lower()
        for spec in manifest["project"]["optional-dependencies"]["research"]
    ]
    expected_imports = {_DIST_TO_IMPORT.get(dist, dist) for dist in declared_dists}

    research = importlib.import_module("alphagpt_binance.research")

    # Verify single-source-of-truth parity with pyproject.toml [research] when nothing is installed.
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert set(research.missing_research_dependencies()) == expected_imports

    # Verify partial install (only torch present) is still rejected until all [research] deps exist.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    assert research.research_dependencies_available() is False
    assert set(research.missing_research_dependencies()) == expected_imports - {"torch"}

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
