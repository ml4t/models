from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CORE_TESTS = (
    "test_configs.py",
    "test_forecasters.py",
    "test_integration_data.py",
    "test_pca_pipeline.py",
    "test_rp_pca.py",
    "test_types.py",
)

REPOSITORY_ONLY_TESTS = frozenset(
    {
        "test_coverage_gate.py",
        "test_release_candidate.py",
        "test_release_workflow.py",
        "test_repo_hygiene.py",
    }
)

DOCUMENTATION_TEST_INPUTS = (
    Path("scripts/ci/readme_smoke.py"),
    Path("README.md"),
    Path("mkdocs.yml"),
    Path("docs"),
)


def _python_executable(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _run(command: list[str], *, cwd: Path | None = None) -> None:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def _wheel(candidate_dir: Path) -> Path:
    wheels = tuple((candidate_dir / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"candidate must contain one wheel, found {len(wheels)}")
    return wheels[0].resolve()


def _new_venv(root: Path, name: str, python_version: str) -> Path:
    venv = root / name
    _run(["uv", "venv", str(venv), "--python", python_version])
    return _python_executable(venv)


def _installed_test_paths(root: Path, mode: str) -> list[str]:
    tests = root / "tests"
    if mode in {"core", "integration"}:
        names = (
            CORE_TESTS
            if mode == "core"
            else ("test_integration_backtest.py", "test_integration_surfaces.py")
        )
        return [str(tests / name) for name in names]
    return [
        str(path)
        for path in sorted(tests.glob("test_*.py"))
        if path.name not in REPOSITORY_ONLY_TESTS
    ]


def _core_smoke(python: Path) -> None:
    script = """
import importlib.resources
import importlib.util

import numpy as np

from ml4t.models import (
    LinearFeaturePortfolioModel,
    LinearPortfolioConfig,
    PCAConfig,
    PCAModel,
    PersistentPanelBatch,
    PortfolioSequenceBatch,
)

assert importlib.util.find_spec("torch") is None
assert importlib.util.find_spec("ml4t.specs") is None
assert importlib.resources.files("ml4t.models").joinpath("py.typed").is_file()
panel = PersistentPanelBatch(returns=np.array([[0.01, 0.02], [0.02, 0.01], [0.03, 0.01]]))
pca = PCAModel(PCAConfig(n_factors=1))
pca.fit(panel)
assert pca.extract(panel).n_periods == 3

portfolio_batch = PortfolioSequenceBatch(
    features=np.array([[[[1.0], [2.0]], [[2.0], [1.0]]]]),
    returns=np.array([[[0.01, 0.02], [0.02, 0.01]]]),
    asset_ids=("A", "B"),
)
portfolio = LinearFeaturePortfolioModel(LinearPortfolioConfig())
portfolio.fit(portfolio_batch)
assert portfolio.predict(
    PortfolioSequenceBatch(features=portfolio_batch.features, asset_ids=portfolio_batch.asset_ids)
).weights.shape == (1, 2, 2)

from ml4t.models import backtest_datafeed_inputs

handoff = backtest_datafeed_inputs(
    prices_path="prices.parquet",
    schema={"volume_col": None, "time_contract_version": 2, "calendar": None},
)
assert handoff.feed_spec["volume_col"] is None
assert handoff.feed_spec["calendar"] is None
assert handoff.feed_spec["time_contract_version"] == 2
"""
    with tempfile.TemporaryDirectory() as directory:
        _run([str(python), "-c", script], cwd=Path(directory))


def _check_consumer_types(python: Path, consumer: Path, root: Path) -> None:
    type_result = subprocess.run(
        [
            str(python),
            "-m",
            "ty",
            "check",
            "--python",
            str(python),
            str(consumer),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if type_result.returncode == 0 or "invalid-assignment" not in (
        type_result.stdout + type_result.stderr
    ):
        raise RuntimeError("installed-wheel consumer type check did not reject an invalid use")


def _inventory(python: Path, destination: Path, *, include: tuple[str, ...] = ()) -> None:
    _run(
        [
            sys.executable,
            str(Path(__file__).with_name("candidate.py")),
            "inventory",
            str(destination),
            "--python",
            str(python),
            "--exclude-project",
            *(argument for requirement in include for argument in ("--include", requirement)),
        ]
    )


def _install(python: Path, requirements: list[str]) -> None:
    _run(
        [
            sys.executable,
            str(Path(__file__).with_name("candidate.py")),
            "install",
            "--python",
            str(python),
            "--",
            *requirements,
        ]
    )


def test_wheel(
    candidate_dir: Path, python_version: str, mode: str, *, audit_dir: Path | None = None
) -> None:
    wheel = _wheel(candidate_dir)
    outcomes = {}
    failures = []
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copytree("tests", root / "tests")
        shutil.copytree("examples", root / "examples")
        for source in DOCUMENTATION_TEST_INPUTS:
            destination = root / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        for profile in ("core",) if mode == "core" else ("core", mode):
            try:
                _test_profile(root, wheel, python_version, profile, audit_dir)
            except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
                failures.append(error)
                outcomes[profile] = "failure"
                print(f"{profile} profile failed: {error}", file=sys.stderr)
            else:
                outcomes[profile] = "success"
            if audit_dir is not None:
                (audit_dir / "installed-profiles.json").write_text(
                    json.dumps(outcomes, indent=2) + "\n", encoding="utf-8"
                )
    if failures:
        raise failures[0]


def _core_quickstarts(root: Path, wheel: Path, python: Path | None, audit_dir: Path | None) -> None:
    failure = None
    if python is not None:
        try:
            _core_smoke(python)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            failure = error
            print(f"core smoke failed: {error}", file=sys.stderr)
    blocks = root / "readme-blocks.json"
    script = str(Path(__file__).with_name("readme_smoke.py").resolve())
    renderer = _new_venv(root, "renderer", "3.12")
    renderer_inventory = (
        audit_dir / "tooling/test-tools-renderer-requirements.txt"
        if audit_dir is not None
        else root / "test-tools-renderer-requirements.txt"
    )
    try:
        _install(renderer, [f"{wheel}[docs]"])
    finally:
        try:
            _inventory(renderer, renderer_inventory)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            failure = failure or error
            print(f"renderer inventory failed: {error}", file=sys.stderr)
    try:
        _run(
            [
                str(renderer),
                "-I",
                script,
                "--readme",
                str(Path("README.md").resolve()),
                "--write-blocks",
                str(blocks),
            ]
        )
    except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
        failure = failure or error
        print(f"quickstart extraction failed: {error}", file=sys.stderr)
    if python is not None and blocks.exists():
        _run([str(python), "-I", script, "--blocks", str(blocks)])
    if failure is not None:
        raise failure


def _test_profile(
    root: Path, wheel: Path, python_version: str, mode: str, audit_dir: Path | None
) -> None:
    extra = "all" if mode == "full" else mode
    requirement = str(wheel) if mode == "core" else f"{wheel}[{extra}]"
    try:
        python = _new_venv(root, mode, python_version)
        _install(python, [requirement])
    except (subprocess.CalledProcessError, RuntimeError, OSError):
        if mode == "core":
            try:
                _core_quickstarts(root, wheel, None, audit_dir)
            except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
                print(f"independent renderer preparation failed: {error}", file=sys.stderr)
        raise
    inventory_failure = None
    runtime_inventory = (
        audit_dir / f"runtime-{extra}-requirements.txt"
        if audit_dir is not None
        else root / f"runtime-{extra}-requirements.txt"
    )
    try:
        _inventory(python, runtime_inventory)
    except (subprocess.CalledProcessError, RuntimeError) as error:
        inventory_failure = error
        print(f"{mode} runtime inventory failed: {error}", file=sys.stderr)
    quickstart_failure = None
    if mode == "core":
        try:
            _core_quickstarts(root, wheel, python, audit_dir)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            quickstart_failure = error
            print(f"core quickstart failed: {error}", file=sys.stderr)
    tools = ["pytest>=9.0.3", *(["pytest-cov>=5.0.0"] if mode == "full" else []), "ty>=0.0.32"]
    _install(
        python,
        [
            *(["--constraint", str(runtime_inventory)] if inventory_failure is None else []),
            *tools,
            *([f"{wheel}[docs]"] if mode == "full" else []),
        ],
    )
    try:
        tested_inventory = root / f"tested-{extra}-requirements.txt"
        _inventory(python, tested_inventory)
        before = set(runtime_inventory.read_text(encoding="utf-8").splitlines())
        after = set(tested_inventory.read_text(encoding="utf-8").splitlines())
        if not before.issubset(after):
            raise RuntimeError(
                f"{mode} tooling changed the exported runtime: {sorted(before - after)}"
            )
    except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
        inventory_failure = inventory_failure or error
        print(f"{mode} test environment inventory failed: {error}", file=sys.stderr)
    if audit_dir is not None:
        try:
            tooling = audit_dir / "tooling" / f"test-tools-{extra}-requirements.txt"
            _inventory(
                python,
                tooling,
                include=(*tools, *(["ml4t-models[docs]"] if mode == "full" else [])),
            )
        except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
            inventory_failure = inventory_failure or error
            print(f"{mode} tooling inventory failed: {error}", file=sys.stderr)
    _test_contracts(python, root, mode)
    if inventory_failure is not None:
        raise inventory_failure
    if quickstart_failure is not None:
        raise quickstart_failure


def _test_contracts(test_python: Path, root: Path, mode: str) -> None:
    selected_tests = _installed_test_paths(root, mode)
    failure = None
    try:
        _run(
            [
                str(test_python),
                "-m",
                "pytest",
                *selected_tests,
                "-q",
                "--tb=short",
            ],
            cwd=root,
        )
    except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
        failure = error
        print(f"{mode} installed API contracts failed: {error}", file=sys.stderr)
    consumer = root / "typed_consumer.py"
    consumer.write_text(
        "from ml4t.models import PCAConfig\n"
        "config = PCAConfig(n_factors=1)\n"
        "invalid: str = config.n_factors\n",
        encoding="utf-8",
    )
    _check_consumer_types(test_python, consumer, root)
    if failure is not None:
        raise failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--python-version", required=True)
    parser.add_argument("--mode", choices=("full", "core", "integration"), required=True)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    test_wheel(args.candidate_dir, args.python_version, args.mode, audit_dir=args.audit_dir)


if __name__ == "__main__":
    main()
