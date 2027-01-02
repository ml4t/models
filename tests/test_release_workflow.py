"""Behavioral contracts for commit-bound release publication."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import runpy
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import yaml

from ml4t.models import __version__
from scripts.ci import hardware_qualification, readme_smoke, release, verify_docs_deployment

ROOT = Path(__file__).parents[1]
COMMIT = "a" * 40
DEPENDENCY_POLICY_DIGEST = "97c4a7fb49982eb95617e346cd1ba60c59d0aa892e15da3e724e69a51e20d1c5"


@pytest.fixture(autouse=True)
def absolute_dependency_policy_path(monkeypatch):
    variable = "ML4T_DEPENDENCY_AUDIT_SCRIPT"
    path = Path(os.environ.get(variable, ROOT / ".audit-policy/scripts/dependency_audit.py"))
    if variable in os.environ or path.is_file():
        monkeypatch.setenv(variable, str(path.resolve()))


def _workflow(name: str) -> dict:
    value = yaml.load(
        (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert isinstance(value, dict)
    return value


def _run_workflow_step(jobs, directory, bash_executable, environment, job, name, expected, label):
    step = next(step for step in jobs[job]["steps"] if step.get("name") == name)
    command = step["run"].replace(
        "${{ steps.setup-python.outputs.python-path }}", environment["UV_PYTHON"]
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
    )
    (directory / f"{label}.stdout").write_text(result.stdout)
    (directory / f"{label}.stderr").write_text(result.stderr)
    assert result.returncode == expected, result.stdout + result.stderr
    return result


def test_preflight_requires_an_unpublished_current_main_candidate() -> None:
    assert (
        release.preflight_failures(
            version="1.2.3",
            source_version="1.2.3",
            candidate_commit=COMMIT,
            workflow_commit=COMMIT,
            checkout_commit=COMMIT,
            main_commit=COMMIT,
            tag_exists=False,
            release_exists=False,
            pypi_exists=False,
        )
        == []
    )

    failures = release.preflight_failures(
        version="v1.2",
        source_version="1.2.2",
        candidate_commit="HEAD",
        workflow_commit="b" * 40,
        checkout_commit="c" * 40,
        main_commit="d" * 40,
        tag_exists=True,
        release_exists=True,
        pypi_exists=True,
    )

    assert len(failures) == 9
    assert "candidate_commit must be a full lowercase commit SHA" in failures
    assert "PyPI version already exists: v1.2" in failures


def test_pypi_publication_must_match_candidate_metadata_and_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    metadata = {
        "author_email": "Stefan Jansen <stefan@applied-ai.com>",
        "classifiers": ["Programming Language :: Python :: 3"],
        "description": "Finance-specific models for asset pricing, prediction, and portfolio learning.",
        "keywords": ["finance"],
        "license": "MIT",
        "maintainer_email": "Stefan Jansen <pm@ml4trading.io>",
        "project_urls": {"Homepage": "https://www.ml4trading.io/"},
        "requires_python": ">=3.12",
    }
    manifest = {
        "name": "ml4t-models",
        "version": "1.2.3",
        "metadata": metadata,
        "artifacts": [
            {"filename": "package.whl", "sha256": "b" * 64, "size": 10},
            {"filename": "package.tar.gz", "sha256": "c" * 64, "size": 20},
        ],
    }
    (tmp_path / "candidate.json").write_text(json.dumps(manifest), encoding="utf-8")
    response = {
        "info": {
            "name": "ml4t-models",
            "version": "1.2.3",
            "author_email": metadata["author_email"],
            "classifiers": metadata["classifiers"],
            "summary": metadata["description"],
            "keywords": "finance",
            "license": "MIT",
            "license_expression": None,
            "maintainer_email": metadata["maintainer_email"],
            "project_urls": metadata["project_urls"],
            "requires_python": metadata["requires_python"],
        },
        "urls": [
            {
                "filename": artifact["filename"],
                "digests": {"sha256": artifact["sha256"]},
                "size": artifact["size"],
            }
            for artifact in manifest["artifacts"]
        ],
    }
    monkeypatch.setattr(release, "_package", lambda _name, _version: response)

    release.verify_publication(tmp_path)
    response["urls"][0]["digests"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="artifacts do not match"):
        release.verify_publication(tmp_path)


def test_published_install_verification_retries_index_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        (
            subprocess.CompletedProcess([], 1),
            subprocess.CompletedProcess([], 1),
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 0),
        )
    )
    commands: list[list[str]] = []
    sleeps: list[int] = []

    def run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        assert check is False
        commands.append(command)
        return next(results)

    monkeypatch.setattr(release.subprocess, "run", run)
    monkeypatch.setattr(release.time, "sleep", sleeps.append)
    release.verify_install(
        "ml4t-models",
        "1.2.3",
        Path("scripts/ci/readme_smoke.py"),
        attempts=3,
        retry_seconds=7,
    )

    assert len(commands) == 4
    assert "ml4t-models[docs]==1.2.3" in commands[0]
    assert "ml4t-models==1.2.3" in commands[-1]
    assert commands[-1][-2:] == ["--expected-version", "1.2.3"]
    assert sleeps == [7, 7]


def test_readme_quick_start_is_an_executable_installed_package_contract() -> None:
    readme = ROOT / "README.md"
    readme_smoke.execute_isolated(readme_smoke.run, readme, __version__)


def test_deployed_docs_default_retry_window_is_four_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def read_identity(_url: str, _commit: str, attempt: int) -> object:
        attempts.append(attempt)
        return {"commit": "stale"}

    monkeypatch.setattr(verify_docs_deployment, "_read_identity", read_identity)
    monkeypatch.setattr(verify_docs_deployment.time, "sleep", sleeps.append)

    with pytest.raises(RuntimeError, match="deployed documentation identity did not match"):
        verify_docs_deployment.verify(
            ("https://example.test/release.json",),
            {"commit": COMMIT},
        )

    assert attempts == list(range(24))
    assert sleeps == [10] * 23


def test_rendered_docs_verifier_requires_exact_release_identity(tmp_path: Path) -> None:
    expected = {"commit": COMMIT, "library": "models", "version": __version__}
    index = tmp_path / "index.html"
    index.write_text(
        '<meta name="ml4t-library" content="models">'
        f'<meta name="ml4t-version" content="{__version__}">'
        f'<meta name="ml4t-commit" content="{COMMIT}">',
        encoding="utf-8",
    )

    verify_docs_deployment.verify_site(tmp_path, expected)
    html = index.read_text(encoding="utf-8").replace(
        f'<meta name="ml4t-version" content="{__version__}">',
        '<meta name="ml4t-version" content="wrong">',
    )
    index.write_text(html, encoding="utf-8")
    with pytest.raises(RuntimeError, match="ml4t-version is 'wrong'"):
        verify_docs_deployment.verify_site(tmp_path, expected)


def test_release_workflow_reuses_one_commit_bound_candidate() -> None:
    ci = _workflow("ci.yml")
    release_workflow = _workflow("release.yml")
    jobs = release_workflow["jobs"]

    assert "workflow_call" in ci["on"]
    assert ci["on"]["workflow_call"]["inputs"]["release_version"]["type"] == "string"
    assert set(release_workflow["on"]) == {"workflow_dispatch"}
    assert set(release_workflow["on"]["workflow_dispatch"]["inputs"]) == {
        "version",
        "candidate_commit",
    }
    assert jobs["qualification"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["qualification"]["with"]["release_version"] == (
        "${{ needs.validate.outputs.version }}"
    )
    assert jobs["select-candidate"]["needs"] == [
        "validate",
        "ecosystem-qualification",
        "qualification",
    ]
    assert jobs["docs"]["needs"] == ["validate", "select-candidate"]
    assert jobs["publish"]["needs"] == [
        "validate",
        "ecosystem-qualification",
        "select-candidate",
        "docs",
    ]
    assert jobs["github-release"]["needs"] == ["validate", "publish", "select-candidate"]
    assert jobs["verify-release"]["needs"] == ["validate", "github-release", "select-candidate"]

    workflow_text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uv build" not in workflow_text
    assert '--target "$CANDIDATE_COMMIT"' in workflow_text
    assert "release.py verify candidate" in workflow_text
    assert "release.py smoke-test" in workflow_text
    assert "candidate.py verify released" in workflow_text
    assert "verify_docs_deployment.py" in workflow_text
    assert "needs.publish.result != 'skipped'" in workflow_text
    assert "Rerun only failed jobs" in workflow_text
    assert "Do not rebuild or reuse this version" in workflow_text


def test_only_release_workflow_can_deploy_documentation() -> None:
    for name in ("ci.yml", "docs.yml", "ecosystem.yml"):
        assert "push-to-another-repository" not in (
            ROOT / ".github" / "workflows" / name
        ).read_text(encoding="utf-8")


def test_standalone_docs_workflow_is_read_only_and_verifies_strict_build() -> None:
    workflow = _workflow("docs.yml")
    build = workflow["jobs"]["build"]
    commands = "\n".join(step.get("run", "") for step in build["steps"])

    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in build
    assert "uv run mkdocs build --strict" in commands
    assert "ML4T_DOCS_SITE=site" in commands
    assert "scripts/ci/verify_docs_deployment.py" in commands


def test_ci_uses_locked_dependencies_and_requires_cuda_for_releases() -> None:
    workflows = [
        (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        for name in ("ci.yml", "release.yml")
    ]
    ci = workflows[0]
    assert 'version: "latest"' not in ci
    assert 'UV_NO_SOURCES: "1"' in ci
    for workflow in workflows:
        sync_commands = [line for line in workflow.splitlines() if "uv sync" in line]
        assert sync_commands
        assert all("--locked" in command for command in sync_commands)
        assert all("--frozen" not in command for command in sync_commands)
    assert "inputs.release_version != ''" in ci


def test_uv_locked_sync_supports_the_no_sources_policy() -> None:
    environment = {**os.environ, "UV_NO_SOURCES": "1"}
    result = subprocess.run(
        ["uv", "sync", "--locked", "--dev", "--dry-run"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


@pytest.fixture
def bash_executable() -> str:
    if sys.platform == "win32":
        git = shutil.which("git")
        assert git is not None, "Git for Windows is required for workflow shell checks"
        bash = Path(git).resolve().parent.parent / "bin" / "bash.exe"
        assert bash.is_file(), f"Git Bash is missing: {bash}"
        return str(bash)
    bash = shutil.which("bash")
    assert bash is not None, "Bash is required for workflow shell checks"
    return bash


@pytest.mark.parametrize(
    ("event", "version", "count"),
    [("pull_request", "", 3), ("schedule", "", 5), ("workflow_call", "0.2.0", 9)],
)
def test_ci_matrix_executes_the_required_cadence(
    tmp_path, event, version, count, bash_executable
) -> None:
    job = _workflow("ci.yml")["jobs"]["policy"]
    command = next(step["run"] for step in job["steps"] if step.get("id") == "matrix")
    output = tmp_path / "outputs"
    subprocess.run(
        [bash_executable, "-e", "-c", command],
        env={
            **os.environ,
            "RELEASE": version,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    entries = json.loads(output.read_text().removeprefix("matrix="))["include"]
    assert len(entries) == count
    assert {item["python-version"] for item in entries if item["os"] == "ubuntu-latest"} == (
        {"3.12", "3.14"} if event == "pull_request" else {"3.12", "3.13", "3.14"}
    )
    if version:
        assert {(item["os"], item["python-version"]) for item in entries} == {
            (host, python)
            for host in ("ubuntu-latest", "macos-latest", "windows-latest")
            for python in ("3.12", "3.13", "3.14")
        }


@pytest.fixture(scope="module")
def pinned_ci_policy() -> Path:
    return _pinned_script(
        "ML4T_CI_POLICY_SCRIPT",
        ".ci-policy/scripts/ci_policy.py",
        "74da30d6a8deb7d1a3b433ebe190f46cdcdea2282b3ea603d5ce7a7bedd4b4ab",
    )


@pytest.fixture(scope="module")
def pinned_dependency_audit() -> Path:
    return _pinned_script(
        "ML4T_DEPENDENCY_AUDIT_SCRIPT",
        ".audit-policy/scripts/dependency_audit.py",
        DEPENDENCY_POLICY_DIGEST,
    )


def _pinned_script(variable, relative, digest) -> Path:
    path = Path(os.environ.get(variable, ROOT / relative))
    if not path.is_file():
        if os.environ.get(variable):
            pytest.fail("The workflow must check out the pinned ecosystem gate before source tests")
        pytest.skip(f"Set {variable} to the immutable ecosystem {relative}")
    assert hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() == digest, (
        "The full CLI regression requires the production policy revision"
    )
    return path.resolve()


def _run_ci_gate(job_name, needs, bash_executable, pinned_ci_policy, environment):
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"][job_name]["steps"]
        if "scripts/ci_policy.py gate" in step.get("run", "")
    ).replace(".ci-policy/scripts/ci_policy.py", shlex.quote(str(pinned_ci_policy)))
    return subprocess.run(
        [bash_executable, "-e", "-c", command],
        capture_output=True,
        text=True,
        env={**os.environ, **environment, "NEEDS_JSON": json.dumps(needs)},
    )


@pytest.mark.parametrize("audit_ok", ["true", "false", ""])
def test_required_ci_rejects_failed_or_missing_macos_audits(
    audit_ok, bash_executable, pinned_ci_policy
):
    jobs = _workflow("ci.yml")["jobs"]
    needs = {name: {"result": "success"} for name in jobs["qualify"]["needs"]}
    needs["cuda-qualification"] = {"result": "skipped"}
    if "macos-audit" in jobs:
        command = next(step["run"] for step in jobs["macos-audit"]["steps"] if "run" in step)
        audit = subprocess.run(
            [bash_executable, "-e", "-c", command],
            env={**os.environ, "MACOS_AUDIT_OK": audit_ok},
            capture_output=True,
            text=True,
        )
        needs["macos-audit"] = {"result": "success" if audit.returncode == 0 else "failure"}
    environment = {
        "DOCS_ONLY": "false",
        "RELEASE": "",
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REF": "refs/pull/73/merge",
    }
    decision = _run_ci_gate("qualify", needs, bash_executable, pinned_ci_policy, environment)
    alias = _run_ci_gate(
        "legacy-decision",
        {"qualify": {"result": "success" if decision.returncode == 0 else "failure"}},
        bash_executable,
        pinned_ci_policy,
        environment,
    )
    expected = 0 if audit_ok == "true" else 1
    assert decision.returncode == expected, decision.stdout + decision.stderr
    assert alias.returncode == expected, alias.stdout + alias.stderr


@pytest.mark.parametrize(
    ("event", "ref", "version", "docs", "cuda_required"),
    [
        ("pull_request", "refs/pull/73/merge", "", "false", False),
        ("push", "refs/heads/main", "", "false", True),
        ("push", "refs/heads/main", "", "true", True),
        ("push", "refs/heads/develop", "", "false", False),
        ("schedule", "refs/heads/main", "", "false", False),
        ("workflow_dispatch", "refs/heads/main", "", "false", False),
        ("workflow_dispatch", "refs/heads/main", "0.2.0", "false", True),
    ],
)
@pytest.mark.parametrize("docs_result", ["success", "failure", "cancelled", "skipped", "missing"])
def test_ci_partition_requires_cuda_on_main_and_releases(
    event, ref, version, docs, cuda_required, docs_result, bash_executable, pinned_ci_policy
) -> None:
    code = (
        "lint",
        "typecheck",
        "coverage",
        "build-candidate",
        "stable-platform",
        "python-prerelease",
        "dependency-audit",
        "macos-audit",
    )
    needs = {name: {"result": "skipped" if docs == "true" else "success"} for name in code}
    needs["policy"] = {"result": "success"}
    needs["audit-baseline"] = {
        "result": "success"
        if docs != "true" and not version and event in {"pull_request", "push"}
        else "skipped"
    }
    needs["cuda-qualification"] = {"result": "success" if cuda_required else "skipped"}
    if docs_result != "missing":
        needs["docs"] = {"result": docs_result}
    result = _run_ci_gate(
        "qualify",
        needs,
        bash_executable,
        pinned_ci_policy,
        {
            "DOCS_ONLY": docs,
            "RELEASE": version,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": ref,
        },
    )
    assert result.returncode == (0 if docs_result == "success" else 1), (
        result.stdout + result.stderr
    )


def test_main_prose_push_cannot_qualify_without_cuda_evidence(bash_executable, pinned_ci_policy):
    jobs = _workflow("ci.yml")["jobs"]
    needs = {name: {"result": "skipped"} for name in jobs["qualify"]["needs"]}
    needs.update(policy={"result": "success"}, docs={"result": "success"})
    environment = {
        "DOCS_ONLY": "true",
        "RELEASE": "",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/main",
    }
    for outcome in ("skipped", "failure", "cancelled", "success"):
        needs["cuda-qualification"] = {"result": outcome}
        decision = _run_ci_gate("qualify", needs, bash_executable, pinned_ci_policy, environment)
        alias = _run_ci_gate(
            "legacy-decision",
            {"qualify": {"result": "success" if decision.returncode == 0 else "failure"}},
            bash_executable,
            pinned_ci_policy,
            environment,
        )
        expected = 0 if outcome == "success" else 1
        assert decision.returncode == expected, decision.stdout + decision.stderr
        assert alias.returncode == expected, alias.stdout + alias.stderr


@pytest.mark.parametrize("job_name", ["build-candidate", "stable-platform"])
@pytest.mark.parametrize("hook_declared", [False, True])
def test_candidate_build_inventory_includes_a_new_backend_requirement(
    tmp_path, bash_executable, job_name, hook_declared
):
    native = job_name == "stable-platform"
    requirement = (
        "typing-extensions>=4.12; sys_platform == 'win32'"
        if native and not hook_declared
        else "typing-extensions>=4.12"
    )
    declared = '["hatchling"]' if hook_declared else f'["hatchling", "{requirement}"]'
    (tmp_path / "pyproject.toml").write_text(
        f"[build-system]\nrequires = {declared}\n"
        'build-backend = "hatchling.build"\n'
        '[project]\nname = "ci-build-probe"\nversion = "0.0.1"\n'
        '[tool.hatch.build.targets.wheel]\npackages = ["src/probe"]\n'
        "[tool.hatch.build.targets.sdist]\n"
        'include = ["src", "hatch_build.py", "pyproject.toml"]\n'
        '[tool.hatch.build.hooks.custom]\npath = "hatch_build.py"\n'
        + (f'dependencies = ["{requirement}"]\n' if hook_declared else "")
    )
    package = tmp_path / "src" / "probe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (tmp_path / "hatch_build.py").write_text(
        "from hatchling.builders.hooks.plugin.interface import BuildHookInterface\n"
        "class CustomBuildHook(BuildHookInterface):\n"
        "    def initialize(self, version, build_data):\n"
        "        import sys\n"
        f"        if {native and not hook_declared!r} is False or sys.platform == 'win32':\n"
        "            from typing_extensions import override\n"
        "            assert callable(override)\n"
    )
    scripts = tmp_path / "scripts" / "ci"
    scripts.mkdir(parents=True)
    for name in ("candidate.py", "dependency_audit.sh"):
        shutil.copy2(ROOT / "scripts/ci" / name, scripts / name)
    job = _workflow("ci.yml")["jobs"][job_name]
    step_name = "Rebuild wheel" if native else "Build candidate"
    command = next(step["run"] for step in job["steps"] if step.get("name") == step_name)
    command = command.replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        check=True,
    )

    directory = tmp_path / ("rebuilt" if native else "candidate")
    inventory = (directory / "build-requirements.txt").read_text()
    has_extra = "typing_extensions==" in inventory or "typing-extensions==" in inventory
    assert has_extra == (hook_declared or not native or sys.platform == "win32")
    assert "hatchling==" in inventory
    assert len(list((directory / "dist").glob("*.whl"))) == 1


def _build_phase_project(tmp_path, exact_pins):
    sdist_requirement = "typing-extensions==4.16.0" if exact_pins else "typing-extensions>=4.12"
    wheel_requirement = (
        "typing-extensions==4.12.2" if exact_pins else "typing-extensions>=4.12,<4.13"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'
        '[project]\nname="ci-build-phase-probe"\nversion="0.0.1"\n'
        '[tool.hatch.build.targets.wheel]\npackages=["src/probe"]\n'
        '[tool.hatch.build.targets.sdist]\ninclude=["src", "hatch_build.py", "pyproject.toml"]\n'
        '[tool.hatch.build.targets.sdist.hooks.custom]\npath="hatch_build.py"\n'
        f'dependencies=["{sdist_requirement}", "editables==0.5"]\n'
        '[tool.hatch.build.targets.wheel.hooks.custom]\npath="hatch_build.py"\n'
        f'dependencies=["{wheel_requirement}"]\n'
    )
    package = tmp_path / "src/probe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (tmp_path / "hatch_build.py").write_text(
        "from importlib.metadata import version\n"
        "from importlib.util import find_spec\n"
        "from hatchling.builders.hooks.plugin.interface import BuildHookInterface\n"
        "class CustomBuildHook(BuildHookInterface):\n"
        "    def initialize(self, version_name, build_data):\n"
        "        assert (find_spec('editables') is not None) == (self.target_name == 'sdist')\n"
        "        print('BUILD-PHASE=' + self.target_name + ':' + version('typing_extensions'))\n"
    )
    scripts = tmp_path / "scripts/ci"
    scripts.mkdir(parents=True)
    for name in ("candidate.py", "dependency_audit.sh"):
        shutil.copy2(ROOT / "scripts/ci" / name, scripts / name)


def _stage_canonical_build_inputs(directory):
    destination = directory / "canonical-inputs/candidate"
    destination.mkdir(parents=True, exist_ok=True)
    for path in (directory / "candidate").glob("build*-requirements.*"):
        shutil.copy2(path, destination / path.name)


def test_build_requirements_cannot_hide_a_nested_source_build_environment(tmp_path):
    _build_phase_project(tmp_path, True)
    dependency = tmp_path / "nested-source"
    dependency.mkdir()
    marker = tmp_path / "nested-backend-executed"
    (dependency / "pyproject.toml").write_text(
        '[build-system]\nrequires=["hatchling", "idna==3.10"]\n'
        'build-backend="hatchling.build"\n'
        '[project]\nname="ci-nested-build-probe"\nversion="0.0.1"\n'
        '[tool.hatch.build.targets.wheel]\npackages=["probe"]\n'
        '[tool.hatch.build.hooks.custom]\npath="hatch_build.py"\n'
    )
    (dependency / "probe").mkdir()
    (dependency / "probe/__init__.py").write_text("")
    (dependency / "hatch_build.py").write_text(
        "from importlib.metadata import version\n"
        "from pathlib import Path\n"
        "from hatchling.builders.hooks.plugin.interface import BuildHookInterface\n"
        "class CustomBuildHook(BuildHookInterface):\n"
        "    def initialize(self, version_name, build_data):\n"
        f"        Path({str(marker)!r}).write_text(version('idna'))\n"
    )
    project = tmp_path / "pyproject.toml"
    original = project.read_text()
    reference = f"ci-nested-build-probe @ {dependency.as_uri()}"
    project.write_text(
        original.replace(
            'requires=["hatchling"]', f'requires=["hatchling", {json.dumps(reference)}]'
        )
    )
    command = [sys.executable, "scripts/ci/candidate.py", "build", "candidate"]
    rejected = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    (tmp_path / "nested-build.stdout").write_text(rejected.stdout)
    (tmp_path / "nested-build.stderr").write_text(rejected.stderr)
    if marker.exists():
        assert marker.read_text() == "3.10"
        inventories = list((tmp_path / "candidate").glob("build*-requirements.txt"))
        assert inventories and all("idna==" not in path.read_text() for path in inventories)
    assert not marker.exists(), "build backend ran in an unreported nested dependency environment"
    assert rejected.returncode != 0, rejected.stdout + rejected.stderr
    project.write_text(original)
    restored = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert restored.returncode == 0, restored.stdout + restored.stderr


@pytest.mark.parametrize(
    ("native", "profile"),
    [
        (False, "build-sdist-hook"),
        (False, "build-sdist"),
        (False, "build-wheel-hook"),
        (False, "build"),
        (True, "build-wheel-hook"),
        (True, "build"),
    ],
)
def test_build_inventory_failure_cannot_suppress_available_artifact_checks(
    tmp_path, bash_executable, pinned_dependency_audit, native, profile
):
    from scripts.ci import candidate

    _build_phase_project(tmp_path, False)
    jobs = _workflow("ci.yml")["jobs"]
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(pinned_dependency_audit),
    }
    execute = partial(_run_workflow_step, jobs, tmp_path, bash_executable, settings)
    execute("build-candidate", "Build candidate", 0, "reference-build")
    candidate.create(tmp_path / "candidate", COMMIT, "b" * 40)
    job = "stable-platform" if native else "build-candidate"
    name = "Rebuild wheel" if native else "Build candidate"
    if native:
        execute(job, name, 0, "reference-native-build")
    directory = tmp_path / ("rebuilt" if native else "candidate")
    inventory = directory / f"{profile}-requirements.txt"
    assert inventory.read_text().strip()
    for artifact in (directory / "dist").iterdir():
        artifact.unlink()
    producer = tmp_path / "scripts/ci/candidate.py"
    original = producer.read_text()
    producer.write_text(
        original.replace(
            '"freeze",',
            f'"freeze", *(["--invalid-inventory-option"] if '
            f'destination.name == "{profile}-requirements.txt" else []),',
            1,
        )
    )
    built = execute(job, name, 0, "build-with-failed-inventory")
    assert list((directory / "dist").glob("*.whl")), built.stdout + built.stderr
    assert "BUILD-PHASE=wheel:" in built.stdout + built.stderr
    assert inventory.read_text().strip(), "the earlier inventory must not qualify a failed export"
    assert inventory.with_suffix(".status").read_text().strip() != "0"
    assert "--invalid-inventory-option" in inventory.with_suffix(".stderr").read_text()
    if native:
        execute(job, "Verify platform-independent wheel contents", 0, "available-wheel-check")
    else:
        assert list((directory / "dist").glob("*.tar.gz"))
        candidate.create(directory, COMMIT, "b" * 40)
        candidate.verify(directory, expected_commit=COMMIT)
        for step in (
            "Install build checks",
            "Export metadata checker inventory",
            "Verify package metadata",
        ):
            execute(job, step, 0, step.lower().replace(" ", "-"))
    if not native:
        _stage_canonical_build_inputs(tmp_path)
    audit_job = job if native else "dependency-audit"
    audit_name = (
        "Audit native build dependencies strictly"
        if native
        else "Audit canonical build dependencies strictly"
    )
    execute(audit_job, audit_name, 2, "failed-inventory-audit")
    reports = tmp_path / "audit-reports"
    assert (reports / f"{profile}-resolution.status").read_text().strip() != "0"
    profiles = {"build", "build-wheel-hook"}
    if not native:
        profiles |= {"build-sdist", "build-sdist-hook"}
    for available in profiles - {profile}:
        report = json.loads((reports / f"{available}.json").read_text())
        assert report["dependencies"]
        assert all(
            not item.get("skip_reason") and not item["vulns"] for item in report["dependencies"]
        )
    producer.write_text(original)
    execute(job, name, 0, "restored-build-inventory")
    if not native:
        _stage_canonical_build_inputs(tmp_path)
    execute(audit_job, audit_name, 0, "restored-inventory-audit")


@pytest.mark.parametrize("exact_pins", [False, True])
def test_build_audit_keeps_versions_used_before_a_wheel_hook_downgrade(
    tmp_path, bash_executable, exact_pins, pinned_dependency_audit
):
    _build_phase_project(tmp_path, exact_pins)
    scripts = tmp_path / "scripts/ci"
    result = subprocess.run(
        [sys.executable, str(scripts / "candidate.py"), "build", "candidate"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout + result.stderr
    versions = dict(
        line.removeprefix("BUILD-PHASE=").split(":")
        for line in output.splitlines()
        if line.startswith("BUILD-PHASE=")
    )
    assert versions["sdist"] != versions["wheel"], output
    _stage_canonical_build_inputs(tmp_path)
    steps = _workflow("ci.yml")["jobs"]["dependency-audit"]["steps"]
    command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Audit canonical build dependencies strictly"
    )
    subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        check=True,
    )
    reports = tmp_path / "audit-reports"
    for target, profile in (("sdist", "build-sdist"), ("wheel", "build")):
        report = json.loads((reports / f"{profile}.json").read_text())
        dependencies = {
            item["name"].replace("_", "-"): item["version"] for item in report["dependencies"]
        }
        assert dependencies["typing-extensions"] == versions[target]
        assert ("editables" in dependencies) == (target == "sdist")


@pytest.mark.parametrize("native", [False, True])
def test_build_backend_failure_preserves_actual_phase_inventories_and_audits(
    tmp_path, bash_executable, native, pinned_dependency_audit
):
    _build_phase_project(tmp_path, True)
    hook = tmp_path / "hatch_build.py"
    hook.write_text(
        hook.read_text() + "        if self.target_name == 'wheel':\n"
        "            raise RuntimeError('intentional wheel backend failure')\n"
    )
    job = _workflow("ci.yml")["jobs"]["stable-platform" if native else "build-candidate"]
    name = "Rebuild wheel" if native else "Build candidate"
    command = next(step["run"] for step in job["steps"] if step.get("name") == name)
    command = command.replace("uv run python", shlex.quote(sys.executable)).replace(
        "${{ steps.setup-python.outputs.python-path }}", sys.executable
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "intentional wheel backend failure" in result.stdout + result.stderr
    profile = "native-build" if native else "canonical-build"
    reports = tmp_path / "audit-reports"
    assert int((reports / f"{profile}-resolution.status").read_text()) != 0
    assert (
        "intentional wheel backend failure"
        in (reports / f"{profile}-resolution.stderr").read_text()
    )
    directory = tmp_path / ("rebuilt" if native else "candidate")
    if not native:
        _stage_canonical_build_inputs(tmp_path)
    steps = (job if native else _workflow("ci.yml")["jobs"]["dependency-audit"])["steps"]
    name = (
        "Audit native build dependencies strictly"
        if native
        else "Audit canonical build dependencies strictly"
    )
    command = next(step["run"] for step in steps if step.get("name") == name)
    audit = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        capture_output=True,
        text=True,
    )
    assert audit.returncode == 0, audit.stdout + audit.stderr
    profiles = ["build", "build-wheel-hook"]
    if not native:
        assert list((directory / "dist").glob("*.tar.gz"))
        profiles += ["build-sdist", "build-sdist-hook"]
    for profile in profiles:
        report = json.loads((tmp_path / f"audit-reports/{profile}.json").read_text())
        assert report["dependencies"]
        assert all(
            not item.get("skip_reason") and not item["vulns"] for item in report["dependencies"]
        )
    assert not list((directory / "dist").glob("*.whl"))


def test_metadata_checks_current_sdist_after_wheel_failure_without_scanning_stale_wheels(
    tmp_path, bash_executable
):
    _build_phase_project(tmp_path, True)
    project = tmp_path / "pyproject.toml"
    project.write_text(
        project.read_text()
        .replace("[project]\n", '[project]\nreadme={file="README.rst",content-type="text/x-rst"}\n')
        .replace('include=["src",', 'include=["README.rst", "src",')
    )
    readme = tmp_path / "README.rst"
    invalid = ".. missing-ci-metadata-directive::\n"
    readme.write_text(invalid)
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    command = [sys.executable, "scripts/ci/candidate.py", "build", "candidate"]
    subprocess.run([*command, "--wheel"], cwd=tmp_path, env=settings, check=True)
    (stale_wheel,) = (tmp_path / "candidate/dist").glob("*.whl")
    project.write_text(project.read_text().replace('version="0.0.1"', 'version="0.0.2"'))
    hook = tmp_path / "hatch_build.py"
    hook.write_text(
        hook.read_text() + "        if self.target_name == 'wheel':\n"
        "            raise RuntimeError('intentional wheel backend failure')\n"
    )
    execute = partial(
        _run_workflow_step, _workflow("ci.yml")["jobs"], tmp_path, bash_executable, settings
    )
    execute("build-candidate", "Install build checks", 0, "metadata-tools")
    for text, expected, label in (
        ("Valid current source distribution.\n", 0, "available-sdist"),
        (invalid, 1, "invalid-current-sdist"),
        ("Restored current source distribution.\n", 0, "restored-current-sdist"),
    ):
        readme.write_text(text)
        result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
        (tmp_path / f"{label}-build.stdout").write_text(result.stdout)
        (tmp_path / f"{label}-build.stderr").write_text(result.stderr)
        assert result.returncode != 0
        assert "intentional wheel backend failure" in result.stderr
        execute("build-candidate", "Verify package metadata", expected, label)
        assert not stale_wheel.exists(), "an earlier wheel remained in the current build output"


@pytest.fixture
def documentation_job_inputs(tmp_path):
    for relative in (
        *(path.name for path in ROOT.glob("*.md")),
        *(path.name for path in ROOT.glob("*.rst")),
        "mkdocs.yml",
        "pyproject.toml",
        "LICENSE",
        "scripts/ci/readme_smoke.py",
        "scripts/ci/verify_docs_deployment.py",
        "tests/test_release_workflow.py",
        "tests/test_examples.py",
    ):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    for directory in ("docs", "examples", "src"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    return tmp_path


def _run_documentation_job(directory, bash_executable, *, core_only=False):
    job = _workflow("ci.yml")["jobs"]["docs"]
    names = {
        "Build docs",
        "Execute quickstart examples",
        "Check root documentation links",
        "Check documentation links",
    }
    if not core_only:
        names.add("Execute documentation examples")
    settings = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "PYTHONPATH": str(ROOT),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        "UV_NO_SYNC": "1",
        "ML4T_DOCS_COMMIT": COMMIT,
    }
    results = [
        subprocess.run(
            [bash_executable, "-e", "-c", step["run"]],
            cwd=directory,
            env=settings,
            capture_output=True,
            text=True,
        )
        for step in job["steps"]
        if step.get("name") in names
    ]
    return subprocess.CompletedProcess(
        ["documentation workflow"],
        next((result.returncode for result in results if result.returncode), 0),
        "\n".join(result.stdout for result in results),
        "\n".join(result.stderr for result in results),
    )


def test_quickstart_failure_cannot_suppress_broader_guide_diagnostics(
    documentation_job_inputs, bash_executable
):
    directory = documentation_job_inputs
    readme = directory / "README.md"
    original = readme.read_text()
    readme.write_text(
        original.replace("```python\n", "```python\nimport missing_ci_quickstart\n", 1)
    )
    guide = directory / "docs/getting-started/independent-guide.md"
    guide.write_text("```python\nimport missing_ci_guide_example\n```\n")
    rejected = _run_documentation_job(directory, bash_executable)
    (directory / "independent-examples-failed.stdout").write_text(rejected.stdout)
    (directory / "independent-examples-failed.stderr").write_text(rejected.stderr)
    assert rejected.returncode != 0
    assert "missing_ci_quickstart" in rejected.stdout + rejected.stderr
    assert "missing_ci_guide_example" in rejected.stdout + rejected.stderr, (
        "a quickstart failure suppressed the broader guide diagnostics"
    )
    readme.write_text(original)
    guide.write_text("```python\nfrom ml4t.models import PCAConfig\nPCAConfig(n_factors=1)\n```\n")
    accepted = _run_documentation_job(directory, bash_executable)
    (directory / "independent-examples-restored.stdout").write_text(accepted.stdout)
    (directory / "independent-examples-restored.stderr").write_text(accepted.stderr)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


@pytest.mark.parametrize("failure", ["execute", "extract"])
def test_failed_readme_keeps_site_quickstart_in_the_core_only_environment(
    documentation_job_inputs, bash_executable, failure
):
    directory = documentation_job_inputs
    readme = directory / "README.md"
    quickstart = directory / "docs/getting-started/quickstart.md"
    original_readme, original_quickstart = readme.read_text(), quickstart.read_text()
    readme.write_text(
        original_readme.replace(
            "```python\n", "```python\nimport missing_ci_readme_dependency\n", 1
        )
        if failure == "execute"
        else original_readme.replace("## Quick Start", "## Removed Quick Start", 1)
    )
    quickstart.write_text(original_quickstart.replace("```python\n", "```python\nimport yaml\n", 1))
    for restored in (False, True):
        if restored:
            readme.write_text(original_readme)
        result = _run_documentation_job(directory, bash_executable, core_only=True)
        (directory / f"isolated-quickstarts-{restored}.stdout").write_text(result.stdout)
        (directory / f"isolated-quickstarts-{restored}.stderr").write_text(result.stderr)
        assert result.returncode != 0
        if not restored:
            expected = "missing_ci_readme_dependency" if failure == "execute" else "no Quick Start"
            assert expected in result.stdout + result.stderr
        assert "No module named 'yaml'" in result.stdout + result.stderr, (
            "README failure suppressed the site's independent core dependency check"
        )
    quickstart.write_text(original_quickstart)
    accepted = _run_documentation_job(directory, bash_executable, core_only=True)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


@pytest.mark.parametrize("document", ["README.md", "docs/getting-started/quickstart.md"])
@pytest.mark.parametrize(
    "source", ["", "import missing_ci_console_prompt\n", ">>> 42 # doctest: +SKIP\n"]
)
def test_console_fence_without_runnable_examples_cannot_qualify_a_quickstart(
    documentation_job_inputs, bash_executable, document, source
):
    path = documentation_job_inputs / document

    def write_console(text):
        path.write_text("# Models\n\n## Quick Start\n\n```pycon\n" + text + "```\n")

    write_console(source)
    rejected = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert rejected.returncode != 0, "a console fence executed no examples and still qualified"
    assert "no runnable examples" in rejected.stdout + rejected.stderr
    write_console(
        ">>> from ml4t.models import PCAConfig\n>>> PCAConfig(n_factors=1).n_factors\n1\n"
    )
    accepted = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


def test_readme_process_environment_cannot_supply_another_guides_input(
    documentation_job_inputs, bash_executable
):
    directory = documentation_job_inputs
    readme = directory / "README.md"
    readme.write_text(
        readme.read_text().replace(
            "```python\n",
            "```python\nimport os\nos.environ['ML4T_DOCUMENT_INPUT'] = 'readme-only'\n",
            1,
        )
    )
    guide = directory / "docs/getting-started/environment-input.md"
    example = "import os\nassert os.environ['ML4T_DOCUMENT_INPUT'] == 'readme-only'\n"
    guide.write_text("```python\n" + example + "```\n")
    rejected = _run_documentation_job(directory, bash_executable)
    (directory / "page-environment-failed.stdout").write_text(rejected.stdout)
    (directory / "page-environment-failed.stderr").write_text(rejected.stderr)
    assert rejected.returncode != 0, "README process state made an independent guide pass"
    assert "ML4T_DOCUMENT_INPUT" in rejected.stdout + rejected.stderr
    guide.write_text(
        "```python\nimport os\nos.environ['ML4T_DOCUMENT_INPUT'] = 'readme-only'\n"
        + example
        + "```\n"
    )
    accepted = _run_documentation_job(directory, bash_executable)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


@pytest.mark.parametrize(
    ("document", "fence_info"),
    [
        ("README.md", "python"),
        ("docs/getting-started/quickstart.md", "python"),
        ("docs/user-guide/latent-factor-pipelines.md", "python"),
        ("docs/user-guide/latent-factor-pipelines.md", 'python title="pipeline.py"'),
        ("docs/getting-started/quickstart.md", 'python title="quickstart.py"'),
        ("docs/getting-started/quickstart.md", '{.python title="quickstart.py"}'),
        ("docs/user-guide/latent-factor-pipelines.md", '{.python title="pipeline.py"}'),
        ("docs/user-guide/direct-asset-prediction.md", '{.python title="example.py"}'),
        ("docs/user-guide/latent-factor-pipelines.md", "pyi"),
        ("docs/user-guide/latent-factor-pipelines.md", ".python"),
        ("docs/user-guide/latent-factor-pipelines.md", ".PY"),
    ],
)
def test_docs_job_rejects_a_broken_executable_example(
    documentation_job_inputs, document, fence_info, bash_executable
):
    tmp_path = documentation_job_inputs
    path = tmp_path / document
    original = path.read_text().replace("```python\n", f"```{fence_info}\n", 1)
    path.write_text(
        original.replace(
            f"```{fence_info}\n",
            f"```{fence_info}\nimport missing_documentation_dependency\n",
            1,
        )
    )
    result = _run_documentation_job(tmp_path, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "missing_documentation_dependency" in result.stdout + result.stderr
    path.write_text(original)
    result = _run_documentation_job(tmp_path, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_baseline_event_identity_cannot_be_overridden_by_checkout(tmp_path, bash_executable, event):
    checkout_snapshot = tmp_path / "audit-baseline/trusted-base.sha"
    checkout_snapshot.parent.mkdir()
    checkout_snapshot.write_text("f" * 40 + "\n")
    runner = tmp_path.parent / (tmp_path.name + "-runner")
    snapshot = runner / "ml4t-audit-baseline/trusted-base.sha"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("e" * 40 + "\n")
    output = tmp_path / "github-output"
    result = subprocess.run(
        [bash_executable, str(ROOT / "scripts/ci/dependency_audit.sh"), "--base"],
        cwd=tmp_path,
        env={
            **os.environ,
            "BASE_SHA": "a" * 40,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": "refs/heads/main" if event == "push" else "refs/pull/73/merge",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(runner),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text().strip() == "sha=" + "a" * 40, (
        "candidate-controlled or retained snapshot replaced the event's trusted base"
    )
    assert snapshot.read_text().strip() == "a" * 40


def test_develop_rerun_uses_event_predecessor_without_a_retained_snapshot(
    tmp_path, bash_executable
):
    output = tmp_path / "github-output"
    settings = {
        **os.environ,
        "BASE_SHA": "a" * 40,
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/develop",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path / "runner"),
    }
    command = [bash_executable, str(ROOT / "scripts/ci/dependency_audit.sh"), "--base"]
    result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text().strip() == "sha=" + "a" * 40
    settings["BASE_SHA"] = "invalid event identity"
    rejected = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert rejected.returncode == 2, (
        "a retained snapshot must not replace an invalid event identity"
    )


@pytest.mark.parametrize(
    "document", ["README.md", "README.rst", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md"]
)
def test_docs_job_rejects_broken_root_local_links(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    original = path.read_text() if path.exists() else ""
    if path.suffix == ".rst":
        broken = "\n`Quickstart <docs/getting-started/missing-quickstart.md>`_\n"
    else:
        broken = "\n[Quickstart][quickstart]\n\n[quickstart]: docs/getting-started/missing-quickstart.md\n"
    path.write_text(original + broken)
    rejected = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert rejected.returncode != 0, "the actual docs job accepted a broken root local link"
    assert "missing-quickstart.md" in rejected.stdout + rejected.stderr
    path.write_text((original + broken).replace("missing-quickstart.md", "quickstart.md"))
    accepted = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


def test_docs_job_checks_a_rendered_fence_after_an_unclosed_quoted_fence(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/getting-started/recovered-fence.md"
    path.write_text(
        "> ```text\nplain\n\n~~~python\n"
        "from ml4t.models import PCAConfig\nPCAConfig(n_factor=1)\n~~~\n"
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TypeError" in result.stdout + result.stderr
    path.write_text(path.read_text().replace("n_factor=", "n_factors="))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_docs_job_does_not_compile_output_with_python_in_its_title(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/getting-started/output-example.md"
    path.write_text('```{.text title="Expected python output"}\nforecast shape: (2, 6)\n```\n')
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr
    path.write_text(path.read_text().replace(".text", ".python"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "SyntaxError" in result.stdout + result.stderr


@pytest.mark.parametrize("container", ['!!! note "Example"', '??? note "Example"', '=== "Python"'])
def test_docs_job_checks_python_inside_a_configured_site_container(
    documentation_job_inputs, bash_executable, container
):
    path = documentation_job_inputs / "docs/getting-started/site-container.md"
    path.write_text(
        f"{container}\n\n    ```python\n    from ml4t.models import PCAConfig\n"
        "    PCAConfig(n_factor=1)\n    ```\n"
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TypeError" in result.stdout + result.stderr
    path.write_text(path.read_text().replace("n_factor=", "n_factors="))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_docs_job_executes_pipeline_blocks_in_the_same_namespace(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/user-guide/latent-factor-pipelines.md"
    path.write_text(path.read_text() + "\n```python\nassert pipeline is not None\n```\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_readme_smoke_executes_a_later_quick_start_block_with_a_heading_like_comment(
    documentation_job_inputs,
):
    path = documentation_job_inputs / "README.md"
    marker = "\n## Model Families"
    original = path.read_text()
    assert marker in original
    path.write_text(
        original.replace(
            marker,
            "\n```python\n## Inspect the fitted model\npipeline.predcit(future)\n```\n" + marker,
            1,
        )
    )
    with pytest.raises(AttributeError, match="predcit"):
        readme_smoke.run(path, __version__)
    path.write_text(path.read_text().replace("predcit", "predict"))
    readme_smoke.run(path, __version__)


def test_readme_smoke_compiles_follow_on_future_imports_as_separate_blocks(
    documentation_job_inputs,
):
    path = documentation_job_inputs / "README.md"
    marker = "\n## Model Families"
    original = path.read_text()
    assert marker in original
    path.write_text(
        original.replace(
            marker,
            "\n```python\nfrom __future__ import annotations\nassert pipeline is not None\n```\n"
            + marker,
            1,
        )
    )
    readme_smoke.run(path, __version__)


@pytest.mark.parametrize("document", ["README.md", "docs/getting-started/quickstart.md"])
def test_docs_job_rejects_a_base_example_dependency_available_only_in_docs(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    original = path.read_text()
    path.write_text(original.replace("```python\n", "```python\nimport yaml\n", 1))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "No module named 'yaml'" in result.stdout + result.stderr
    path.write_text(original)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_docs_job_executes_the_site_quickstart_without_readme_namespace_leaks(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/getting-started/quickstart.md"
    path.write_text(
        path.read_text().replace(
            "```python\n", "```python\nassert 'pipeline' not in globals()\n", 1
        )
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_docs_job_preserves_import_guards_and_exception_handlers(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/getting-started/guarded-import.md"
    path.write_text(
        "```python\nimport sys\nif sys.platform == 'unavailable-platform':\n"
        "    import platform_only_dependency\n"
        "try:\n    import unavailable_optional_dependency\n"
        "except ModuleNotFoundError:\n    pass\n```\n"
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr
    path.write_text(path.read_text().replace("== 'unavailable-platform'", "== sys.platform"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "platform_only_dependency" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "document",
    ["README.md", "docs/getting-started/annotations.md", "docs/getting-started/quickstart.md"],
)
def test_docs_job_uses_the_examples_own_annotation_semantics(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    original = path.read_text() if path.exists() else ""
    block = "```python\ndef annotated(value: UndefinedAnnotation):\n    return value\nannotated.__annotations__\n```\n"
    if document == "README.md":
        source = original.replace("\n## Model Families", "\n" + block + "\n## Model Families", 1)
    else:
        source = original + "\n" + block
    path.write_text(source)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "UndefinedAnnotation" in result.stdout + result.stderr
    path.write_text(
        source.replace("def annotated", "from __future__ import annotations\ndef annotated")
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("document", "correct", "broken"),
    [
        ("direct-asset-prediction.md", "model.predict(test_batch)", "model.predcit(test_batch)"),
        ("stochastic-discount-factor.md", "model.extract(batch)", "model.extrcat(batch)"),
    ],
)
def test_docs_job_rejects_a_broken_guide_api_call(
    documentation_job_inputs, bash_executable, document, correct, broken
):
    path = documentation_job_inputs / "docs/user-guide" / document
    original = path.read_text()
    assert correct in original
    path.write_text(original.replace(correct, broken, 1))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "AttributeError" in result.stdout + result.stderr
    path.write_text(original)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_documented_pipeline_composition_executes() -> None:
    path = ROOT / "docs/user-guide/latent-factor-pipelines.md"
    sources = readme_smoke.extract_python_blocks(
        path.read_text(encoding="utf-8"), config_file=ROOT / "mkdocs.yml"
    )
    assert sources, "Pipeline guide must contain an executable Python example"
    namespace = {"__name__": "__main__"}
    readme_smoke.execute_isolated(
        readme_smoke.execute_blocks, sources, namespace, filename=str(path)
    )


def test_documented_markdown_examples_execute() -> None:
    cross_section = hardware_qualification._cross_section()
    portfolio = hardware_qualification._portfolio_batch()
    batches = [
        replace(
            cross_section,
            characteristics=cross_section.characteristics[span],
            returns=cross_section.returns[span],
            context_features=cross_section.context_features[span],
            timestamps=cross_section.timestamps[span],
        )
        for span in (slice(0, 4), slice(4, 6), slice(6, 8))
    ]
    forecast = runpy.run_path(str(ROOT / "examples/latent_factor_pipeline.py"))[
        "prediction"
    ].asset_forecast
    paths = [
        *ROOT.glob("*.md"),
        *ROOT.glob("*.rst"),
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "docs").rglob("*.rst"),
    ]
    inputs = {
        "docs/user-guide/stochastic-discount-factor.md": {"batch": cross_section},
        "docs/user-guide/direct-asset-prediction.md": {
            "train_batch": batches[0],
            "val_batch": batches[1],
            "test_batch": batches[2],
        },
        "docs/user-guide/integration.md": {"asset_forecast": forecast},
        "docs/user-guide/data-contracts.md": {
            "returns_tn": portfolio.returns[0],
            "chars_tnp": portfolio.features[0],
            "context_tq": np.zeros((portfolio.features.shape[1], 2)),
            "mask_tn": np.ones(portfolio.returns.shape[1:], dtype=bool),
            "timestamps": portfolio.timestamps,
            "asset_ids": portfolio.asset_ids,
            "features_btnf": portfolio.features,
            "returns_btn": portfolio.returns,
            "prev_weights_bn": None,
            "costs_n": None,
            "group_ids_n": None,
            "adjacency_nn": None,
        },
    }
    failures = []
    for path in sorted(paths):
        namespace = {"__name__": "__main__", **inputs.get(path.relative_to(ROOT).as_posix(), {})}
        try:
            readme_smoke.execute_isolated(
                readme_smoke.execute_document, path, namespace, config_file=ROOT / "mkdocs.yml"
            )
        except RuntimeError as error:
            failures.append(RuntimeError(f"{path.relative_to(ROOT)}: {error}"))
    if failures:
        raise ExceptionGroup("Documentation examples failed", failures)


@pytest.mark.parametrize("quickstarts", [False, True])
@pytest.mark.parametrize("state", ["file", "process"])
def test_docs_job_rejects_files_and_process_state_supplied_by_another_page(
    documentation_job_inputs, bash_executable, quickstarts, state
):
    if state == "file":
        producer = "from pathlib import Path\nPath('undeclared-input.txt').write_text('42')\n"
        consumer = (
            "from pathlib import Path\nassert Path('undeclared-input.txt').read_text() == '42'\n"
        )
        failure = "FileNotFoundError"
    else:
        producer = "import builtins\nbuiltins.undeclared_document_input = 42\n"
        consumer = "import builtins\nassert builtins.undeclared_document_input == 42\n"
        failure = "AttributeError"

    def block(source):
        return f"\n```python\n{source}```\n"

    if quickstarts:
        first = documentation_job_inputs / "README.md"
        first.write_text(
            first.read_text().replace(
                "\n## Model Families", block(producer) + "\n## Model Families", 1
            )
        )
        second = documentation_job_inputs / "docs/getting-started/quickstart.md"
    else:
        first = documentation_job_inputs / "docs/getting-started/isolated-1.md"
        first.write_text(block(producer))
        second = documentation_job_inputs / "docs/getting-started/isolated-2.md"
    original = second.read_text() if second.exists() else ""
    second.write_text(original + block(consumer))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    (documentation_job_inputs / f"{state}-leak.stdout").write_text(result.stdout)
    (documentation_job_inputs / f"{state}-leak.stderr").write_text(result.stderr)
    assert result.returncode != 0, "another document supplied an undeclared dependency"
    assert failure in result.stdout + result.stderr
    second.write_text(original + block(producer) + block(consumer))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("quickstart", [False, True])
def test_docs_job_rejects_zero_exit_before_later_blocks_execute(
    documentation_job_inputs, bash_executable, quickstart
):
    if quickstart:
        path = documentation_job_inputs / "README.md"
        original = path.read_text()
    else:
        path = documentation_job_inputs / "docs/getting-started/early-exit.md"
        original = ""
    blocks = (
        "\n```python\nimport sys\nsys.exit(0)\n```\n"
        "\n```python\nfrom ml4t.models import PCAConfig\nPCAConfig(n_factor=1)\n```\n"
    )

    def write(source):
        path.write_text(
            original.replace("\n## Model Families", source + "\n## Model Families", 1)
            if quickstart
            else original + source
        )

    write(blocks)
    result = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=quickstart)
    (documentation_job_inputs / "early-exit.stdout").write_text(result.stdout)
    (documentation_job_inputs / "early-exit.stderr").write_text(result.stderr)
    assert result.returncode != 0, "a successful worker exit hid an unexecuted broken example"
    write(blocks.replace("sys.exit(0)", "assert sys.version_info >= (3, 12)"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=quickstart)
    assert result.returncode != 0 and "TypeError" in result.stdout + result.stderr
    write(
        blocks.replace("sys.exit(0)", "assert sys.version_info >= (3, 12)").replace(
            "n_factor=", "n_factors="
        )
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=quickstart)
    assert result.returncode == 0, result.stdout + result.stderr


def test_canonical_input_download_diagnostic_keeps_a_missing_id_blocking(tmp_path, bash_executable):
    step = next(
        step
        for step in _workflow("ci.yml")["jobs"]["dependency-audit"]["steps"]
        if step.get("name") == "Retain canonical input download failure"
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={**os.environ, "DOWNLOAD_OUTCOME": "skipped", "EXPECTED_ARTIFACT_ID": ""},
        capture_output=True,
        text=True,
    )
    diagnostic = json.loads((tmp_path / "audit-reports/canonical-input-download.json").read_text())
    assert diagnostic == {"outcome": "skipped", "expected_artifact_id": ""}
    assert result.returncode != 0, "missing producer artifact ID escaped the audit gate"


def test_docs_job_rejects_a_missing_calendar_handoff_import(
    documentation_job_inputs, bash_executable
):
    path = documentation_job_inputs / "docs/user-guide/integration.md"
    original = path.read_text()
    path.write_text(
        original.replace("from ml4t.models import backtest_inputs_from_asset_forecast\n", "", 1)
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "NameError" in result.stdout + result.stderr
    assert "backtest_inputs_from_asset_forecast" in result.stdout + result.stderr
    path.write_text(original)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("document", "source", "definition"),
    [
        (
            "docs/getting-started/undeclared-input.md",
            "print(batch.returns.shape)",
            "import numpy as np\nfrom ml4t.models import CrossSectionBatch\n"
            "batch = CrossSectionBatch(characteristics=np.ones((2, 3, 1)), "
            "returns=np.zeros((2, 3)))\n",
        ),
        (
            "docs/user-guide/stochastic-discount-factor.md",
            "print(returns_tn.shape)",
            "import numpy as np\nreturns_tn = np.zeros((2, 3))\n",
        ),
    ],
)
def test_docs_job_rejects_inputs_not_declared_by_that_page(
    documentation_job_inputs, bash_executable, document, source, definition
):
    path = documentation_job_inputs / document
    original = path.read_text() if path.exists() else ""
    path.write_text(original + f"\n```python\n{source}\n```\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    (documentation_job_inputs / "undeclared-input.stdout").write_text(result.stdout)
    (documentation_job_inputs / "undeclared-input.stderr").write_text(result.stderr)
    assert result.returncode != 0, "an undeclared input escaped the actual documentation gate"
    assert "NameError" in result.stdout + result.stderr
    path.write_text(original + f"\n```python\n{definition}{source}\n```\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    (documentation_job_inputs / "declared-input.stdout").write_text(result.stdout)
    (documentation_job_inputs / "declared-input.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "document",
    [
        "README.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CHANGELOG.md",
        "README.rst",
        "docs/getting-started/additional-example.md",
        "docs/getting-started/additional-example.rst",
    ],
)
def test_docs_job_rejects_an_additional_example_with_a_broken_api_call(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    if document == "README.md":
        original = path.read_text()
        marker = "\n## Model Families"
        assert marker in original
        source = "from ml4t.models import PCAModel\npipeline.predcit(future)\n"
        path.write_text(original.replace(marker, f"\n```python\n{source}```\n{marker}", 1))
    elif path.suffix == ".rst":
        directive = "code:: Python3" if document == "README.rst" else "code-block:: python"
        options = "" if document == "README.rst" else "\n    :number-lines: 7"
        path.write_text(
            f".. {directive}{options}\n\n    from ml4t.models import PCAConfig\n    PCAConfig(n_factor=1)\n"
        )
    else:
        path.write_text(
            "```python\nfrom ml4t.models import PCAConfig\nPCAConfig(n_factor=1)\n```\n"
        )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "AttributeError" in result.stdout + result.stderr or "TypeError" in (
        result.stdout + result.stderr
    )
    path.write_text(
        path.read_text().replace("predcit", "predict").replace("n_factor=", "n_factors=")
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("document", ["README.rst", "docs/getting-started/doctest.rst"])
def test_docs_job_rejects_broken_rst_doctests_and_checks_their_output(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    source = (
        ".. code-block:: python\n\n    from ml4t.models import PCAConfig\n"
        "    factor_count = 1\n\n"
        ">>> config = PCAConfig(n_factor=factor_count)\n"
        ">>> config.n_factors\n1\n"
    )
    path.write_text(source)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TypeError" in result.stdout + result.stderr
    source = source.replace("n_factor=", "n_factors=")
    path.write_text(source.replace("config.n_factors\n1", "config.n_factors\n2"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "doctest failed" in result.stdout + result.stderr
    path.write_text(
        source + "\n.. code:: python\n\n    assert config.n_factors == factor_count\n"
        "    factor_count += 1\n\n"
        ">>> for count in range(config.n_factors, factor_count + 1):\n"
        "...     print(count)\n1\n2\n"
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("document", "language"),
    [
        ("README.md", "pycon"),
        ("docs/getting-started/quickstart.md", "python-console"),
        ("README.rst", "python-console"),
        ("docs/getting-started/console.rst", "pycon"),
    ],
)
def test_docs_job_checks_console_api_output_and_core_dependency_isolation(
    documentation_job_inputs, bash_executable, document, language
):
    path = documentation_job_inputs / document
    original = path.read_text() if path.exists() else ""
    example = (
        ">>> from ml4t.models import PCAConfig\n>>> print(PCAConfig(n_factor=1).n_factors)\n1\n"
    )

    def write_example(source):
        if path.suffix == ".rst":
            path.write_text(
                f".. code-block:: {language}\n\n"
                + "\n".join("    " + line for line in source.splitlines())
                + "\n"
            )
        else:
            block = f"\n```{language}\n{source}```\n"
            path.write_text(
                original.replace("\n## Model Families", block + "\n## Model Families", 1)
                if document == "README.md"
                else original + block
            )

    write_example(example)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TypeError" in result.stdout + result.stderr
    example = example.replace("n_factor=", "n_factors=")
    write_example(example.replace(".n_factors)\n1", ".n_factors)\n2"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "doctest failed" in result.stdout + result.stderr
    if path.suffix == ".md":
        write_example(">>> import yaml\n" + example)
        result = _run_documentation_job(documentation_job_inputs, bash_executable)
        assert result.returncode != 0, result.stdout + result.stderr
        assert "No module named 'yaml'" in result.stdout + result.stderr
    write_example(example)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("quickstarts", [False, True])
def test_docs_job_rejects_console_display_state_from_another_page(
    documentation_job_inputs, bash_executable, quickstarts
):
    if quickstarts:
        first = documentation_job_inputs / "README.md"
        second = documentation_job_inputs / "docs/getting-started/quickstart.md"
        original = first.read_text()
        first.write_text(
            original.replace(
                "\n## Model Families", "\n```pycon\n>>> 42\n42\n```\n\n## Model Families", 1
            )
        )
    else:
        first = documentation_job_inputs / "docs/getting-started/console-1.md"
        second = documentation_job_inputs / "docs/getting-started/console-2.md"
        first.write_text("```pycon\n>>> 42\n42\n```\n")
    original = second.read_text() if second.exists() else ""
    second.write_text(original + "\n```pycon\n>>> _\n42\n```\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    (documentation_job_inputs / "console-page-leak.stdout").write_text(result.stdout)
    (documentation_job_inputs / "console-page-leak.stderr").write_text(result.stderr)
    assert result.returncode != 0, "a new page inherited another page's displayed value"
    assert "NameError" in result.stdout + result.stderr
    second.write_text(original + "\n```pycon\n>>> 42\n42\n```\n```pycon\n>>> _\n42\n```\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("preexisting", [False, True])
def test_console_execution_restores_process_display_state_even_after_failure(
    monkeypatch, preexisting
):
    if preexisting:
        monkeypatch.setattr(builtins, "_", 99, raising=False)
    else:
        monkeypatch.delattr(builtins, "_", raising=False)
    readme_smoke.execute_blocks([(">>> 42\n42\n", True)], {}, filename="first-page.md")
    assert getattr(builtins, "_", None) == (99 if preexisting else None)
    with pytest.raises(RuntimeError, match="doctest failed"):
        readme_smoke.execute_blocks([(">>> 42\n41\n", True)], {}, filename="failed-page.md")
    assert getattr(builtins, "_", None) == (99 if preexisting else None)


@pytest.mark.parametrize("document", ["README.md", "docs/getting-started/console-flags.md"])
def test_console_annotations_do_not_inherit_flags_from_plain_code(
    documentation_job_inputs, bash_executable, document
):
    path = documentation_job_inputs / document
    original = path.read_text() if path.exists() else ""
    block = (
        "\n```python\nfrom __future__ import annotations\n```\n"
        "```pycon\n>>> def annotated(value: MissingConsoleAnnotation):\n...     return value\n"
        ">>> annotated.__annotations__\n{'value': 'MissingConsoleAnnotation'}\n```\n"
    )

    def write_example(text):
        path.write_text(
            original.replace("\n## Model Families", text + "\n## Model Families", 1)
            if document == "README.md"
            else original + text
        )

    write_example(block)
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    (documentation_job_inputs / "console-flags.stdout").write_text(result.stdout)
    (documentation_job_inputs / "console-flags.stderr").write_text(result.stderr)
    assert result.returncode != 0, "plain-code future imports leaked into the console"
    assert "MissingConsoleAnnotation" in result.stdout + result.stderr
    write_example(
        block.replace(
            "```pycon\n", "```pycon\n>>> from __future__ import annotations # doctest: +SKIP\n"
        )
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode != 0, "a skipped console import changed subsequent compiler flags"
    write_example(block.replace("```pycon\n", "```pycon\n>>> from __future__ import annotations\n"))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr
    write_example(
        block.replace(
            "```pycon\n", "```pycon\n>>> from __future__ import annotations\n```\n```pycon\n"
        )
    )
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("profile", ["runtime", "minimum", "build", "optional-release"])
def test_audits_reject_empty_inventory_from_a_real_environment(
    tmp_path, bash_executable, pinned_dependency_audit, profile
):
    from scripts.ci import candidate

    environment = tmp_path / "empty-environment"
    subprocess.run(["uv", "venv", str(environment), "--python", sys.executable], check=True)
    requirements = tmp_path / "empty-requirements.txt"
    candidate.freeze_requirements(requirements, str(environment), exclude_project=True)
    assert not requirements.read_text().strip()
    script = str(ROOT / "scripts/ci/dependency_audit.sh")
    if profile == "build":
        for phase in ["build", "build-wheel-hook", "build-sdist", "build-sdist-hook"]:
            candidate._record_build_inventory(
                tmp_path / f"{phase}-requirements.txt", str(environment)
            )
        arguments = ["--build", str(tmp_path), "sdist"]
    elif profile == "optional-release":
        arguments = ["--optional", "runtime-all", str(requirements)]
    else:
        arguments = ["--strict", profile, str(requirements)]
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(pinned_dependency_audit.resolve()),
        "RELEASE_VERSION": "0.0.1",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
    }
    result = subprocess.run(
        [bash_executable, script, *arguments],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / "empty-scan.stdout").write_text(result.stdout)
    (tmp_path / "empty-scan.stderr").write_text(result.stderr)
    assert result.returncode == 2, "an empty exported inventory passed the production scanner"
    reports = tmp_path / "audit-reports"
    name = "runtime-all-candidate" if profile == "optional-release" else profile
    assert (reports / f"{name}.status").read_text().strip() == "0"
    assert (reports / f"{name}-validation.status").read_text().strip() == "2"
    assert (reports / f"{name}-validation.stderr").read_text()
    assert (reports / f"{name}.stdout").is_file()
    subprocess.run(
        ["uv", "pip", "install", "--python", str(environment), f"numpy=={np.__version__}"],
        check=True,
    )
    candidate.freeze_requirements(requirements, str(environment), exclude_project=True)
    if profile == "build":
        for phase in ["build", "build-wheel-hook", "build-sdist", "build-sdist-hook"]:
            candidate._record_build_inventory(
                tmp_path / f"{phase}-requirements.txt", str(environment)
            )
    result = subprocess.run(
        [bash_executable, script, *arguments],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_strict_scan_rejects_a_report_that_omits_an_exported_package(
    tmp_path, bash_executable, pinned_dependency_audit
):
    from scripts.ci import candidate

    _copy_audit_inputs(None, tmp_path)
    environment = tmp_path / "runtime"
    subprocess.run(["uv", "venv", str(environment), "--python", sys.executable], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(environment),
            f"numpy=={np.__version__}",
            "packaging",
        ],
        check=True,
    )
    requirements = tmp_path / "requirements.txt"
    candidate.freeze_requirements(requirements, str(environment), exclude_project=True)
    filtered = tmp_path / "filtered-requirements.txt"
    filtered.write_text(f"numpy=={np.__version__}\n")
    script = tmp_path / "scripts/ci/dependency_audit.sh"
    original = script.read_text()
    script.write_text(
        original.replace(
            '--requirement "$requirements"', f"--requirement {shlex.quote(str(filtered))}", 1
        )
    )
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(pinned_dependency_audit.resolve()),
    }
    command = [bash_executable, str(script), "--strict", "runtime", str(requirements)]
    result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert result.returncode == 2, (
        "scanner omitted packaging but the strict gate accepted its report"
    )
    reports = tmp_path / "audit-reports"
    (reports / "omitted-package.stdout").write_text(result.stdout)
    (reports / "omitted-package.stderr").write_text(result.stderr)
    assert "coverage" in (reports / "runtime-validation.stderr").read_text()
    script.write_text(original)
    result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failure", ["interpreter", "index"])
def test_audit_retains_real_scanner_setup_failure(tmp_path, bash_executable, failure):
    _copy_audit_inputs(None, tmp_path)
    script = tmp_path / "scripts/ci/dependency_audit.sh"
    environment = {**os.environ, "UV_PYTHON": sys.executable}
    if failure == "interpreter":
        environment["UV_PYTHON"] = str(tmp_path / "missing-interpreter")
    else:
        script.write_text(
            script.read_text().replace(
                "--default-index https://pypi.org/simple pip-audit",
                "--default-index http://127.0.0.1:1/simple --no-cache pip-audit",
                1,
            )
        )
    result = subprocess.run(
        [
            bash_executable,
            str(script),
            "--strict",
            "runtime",
            "unused.txt",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    reports = tmp_path / "audit-reports"
    assert int((reports / "runtime-scanner-setup.status").read_text()) != 0
    assert (reports / "runtime-scanner-setup.stderr").read_text()


@pytest.mark.parametrize("setting", ["file", "environment"])
def test_candidate_index_settings_cannot_change_the_trusted_scanner(
    tmp_path, bash_executable, pinned_dependency_audit, setting
):
    _copy_audit_inputs(None, tmp_path)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging==25.0\n")
    environment = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "UV_HTTP_RETRIES": "0",
        "UV_HTTP_TIMEOUT": "1",
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(pinned_dependency_audit.resolve()),
    }
    if setting == "file":
        (tmp_path / "uv.toml").write_text('[pip]\nindex-url="http://127.0.0.1:1/simple"\n')
    else:
        environment["UV_DEFAULT_INDEX"] = "http://127.0.0.1:1/simple"
    result = subprocess.run(
        [
            bash_executable,
            "scripts/ci/dependency_audit.sh",
            "--strict",
            "runtime",
            str(requirements),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    (tmp_path / "scanner-index.stdout").write_text(result.stdout)
    (tmp_path / "scanner-index.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    reports = tmp_path / "audit-reports"
    assert (reports / "runtime-scanner-setup.status").read_text().strip() == "0"
    assert (reports / "runtime.status").read_text().strip() == "0"
    assert (reports / "runtime-validation.status").read_text().strip() == "0"


@pytest.mark.parametrize(
    ("opening", "body_prefix"),
    [
        ("> ```python\n", "> "),
        ("> > ```Python3\n", "> > "),
        ('> - Example\n>\n>     ```{.py3 title="config.py"}\n', ">     "),
    ],
)
def test_docs_job_rejects_broken_python_inside_markdown_containers(
    documentation_job_inputs, bash_executable, opening, body_prefix
):
    path = documentation_job_inputs / "docs/getting-started/container-example.md"
    lines = [
        "from ml4t.models import PCAConfig",
        "def config():",
        "    return PCAConfig(n_factor=1)",
        "config()",
        "```",
    ]
    path.write_text(opening + "\n".join(body_prefix + line for line in lines) + "\n")
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "TypeError" in result.stdout + result.stderr
    path.write_text(path.read_text().replace("n_factor=", "n_factors="))
    result = _run_documentation_job(documentation_job_inputs, bash_executable)
    assert result.returncode == 0, result.stdout + result.stderr


def test_later_audit_preserves_the_setup_failure_that_blocked_an_earlier_profile(
    tmp_path, bash_executable, pinned_dependency_audit
):
    script = ROOT / "scripts/ci/dependency_audit.sh"
    result = subprocess.run(
        [bash_executable, str(script), "--strict", "runtime", "unused.txt"],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": str(tmp_path / "missing-interpreter")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    requirements = tmp_path / "build.txt"
    requirements.write_text(f"numpy=={np.__version__}\n")
    result = subprocess.run(
        [bash_executable, str(script), "--strict", "build", str(requirements)],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reports = tmp_path / "audit-reports"
    assert int((reports / "runtime-scanner-setup.status").read_text()) != 0
    assert (reports / "runtime-scanner-setup.stderr").read_text()
    assert (reports / "build-scanner-setup.status").read_text().strip() == "0"


@pytest.mark.parametrize("profile", ["runtime", "minimum"])
@pytest.mark.parametrize("failure", ["interpreter", "index"])
def test_runtime_resolution_failure_retains_its_profile_diagnostics(
    candidate_dir, tmp_path, bash_executable, profile, failure
):
    _copy_audit_inputs(candidate_dir, tmp_path)
    interpreter = subprocess.check_output(["uv", "python", "find", "3.12"], text=True).strip()
    environment = {**os.environ, "UV_PYTHON": interpreter}
    if failure == "interpreter":
        environment["UV_PYTHON"] = str(tmp_path / "missing-interpreter")
    else:
        environment.update(
            UV_DEFAULT_INDEX="http://127.0.0.1:1/simple", UV_HTTP_RETRIES="0", UV_HTTP_TIMEOUT="1"
        )
    result = _run_runtime_audit(tmp_path, bash_executable, profile, environment)
    assert result.returncode != 0, result.stdout + result.stderr
    report = tmp_path / "audit-reports" / f"{profile}-resolution"
    assert int(report.with_suffix(".status").read_text()) != 0
    assert report.with_suffix(".stderr").read_text()


def _copy_audit_inputs(candidate_dir, directory):
    if candidate_dir is not None:
        shutil.copytree(candidate_dir, directory / "candidate")
    (directory / "audit-reports").mkdir()
    scripts = directory / "scripts/ci"
    scripts.mkdir(parents=True)
    for name in ("dependency_audit.sh", "candidate.py"):
        shutil.copy2(ROOT / "scripts/ci" / name, scripts / name)


def _run_runtime_audit(directory, bash_executable, profile, environment):
    names = {
        "runtime": {
            "Audit default runtime and build dependencies strictly",
            "Audit default runtime dependencies strictly",
        },
        "minimum": {"Audit supported minimum dependencies"},
    }
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"]["dependency-audit"]["steps"]
        if step.get("name") in names[profile]
    )
    command = command.replace(
        "${{ steps.setup-python.outputs.python-path }}", environment["UV_PYTHON"]
    )
    return subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_minimum_audit_excludes_test_and_scanner_dependencies(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_audit_inputs(candidate_dir, tmp_path)
    interpreter = subprocess.check_output(["uv", "python", "find", "3.12"], text=True).strip()
    result = _run_runtime_audit(
        tmp_path, bash_executable, "minimum", {**os.environ, "UV_PYTHON": interpreter}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    requirements = (tmp_path / "audit-reports/minimum-requirements.txt").read_text()
    assert "pytest==" not in requirements
    assert "pip-audit==" not in requirements
    for requirement in ("numpy==1.26.0", "torch==2.13.0", "polars==1.0.0", "ml4t-specs==0.2.0"):
        assert requirement in requirements
    report = json.loads((tmp_path / "audit-reports/minimum.json").read_text())
    assert report["dependencies"]
    assert all(not item.get("skip_reason") and not item["vulns"] for item in report["dependencies"])


def test_build_audit_survives_a_runtime_artifact_install_failure(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_audit_inputs(candidate_dir, tmp_path)
    _stage_canonical_build_inputs(tmp_path)
    wheel = next((tmp_path / "candidate/dist").glob("*.whl"))
    wheel.write_bytes(b"corrupted artifact download")
    environment = {**os.environ, "UV_PYTHON": sys.executable}
    result = _run_runtime_audit(tmp_path, bash_executable, "runtime", environment)
    assert result.returncode != 0, result.stdout + result.stderr
    steps = _workflow("ci.yml")["jobs"]["dependency-audit"]["steps"]
    command = next(
        (
            step["run"]
            for step in steps
            if step.get("name") == "Audit canonical build dependencies strictly"
        ),
        "true",
    )
    subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=environment,
        check=True,
    )
    reports = tmp_path / "audit-reports"
    assert int((reports / "runtime-resolution.status").read_text()) != 0
    assert (reports / "runtime-resolution.stderr").read_text()
    report = json.loads((reports / "build.json").read_text())
    assert report["dependencies"]
    assert (reports / "build.status").read_text().strip() == "0"
    (tmp_path / "canonical-inputs/candidate/build-sdist-hook-requirements.txt").unlink()
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert int((reports / "build-sdist-hook-resolution.status").read_text()) != 0
    assert (reports / "build-sdist-hook-resolution.stderr").read_text()
    assert (reports / "build.status").read_text().strip() == "0"


def _copy_installed_inputs(candidate_dir, directory):
    _copy_audit_inputs(candidate_dir, directory)
    for name in ("test_wheel.py", "readme_smoke.py"):
        shutil.copy2(ROOT / "scripts/ci" / name, directory / "scripts/ci" / name)
    for relative in ("README.md", "mkdocs.yml"):
        shutil.copy2(ROOT / relative, directory / relative)
    for name in ("tests", "examples", "docs"):
        shutil.copytree(ROOT / name, directory / name)


def _copy_source_and_installed_inputs(candidate_dir, directory):
    _copy_installed_inputs(candidate_dir, directory)
    shutil.copytree(ROOT / "src", directory / "src")
    for name in ("pyproject.toml", "uv.lock", "LICENSE", "SECURITY.md", "CHANGELOG.md"):
        shutil.copy2(ROOT / name, directory / name)


def _break_contributor_environment(directory):
    project = directory / "pyproject.toml"
    metadata = project.read_text()
    project.write_text(
        metadata.replace(
            "dev = [\n    { include-group",
            'dev = [\n    "missing-ci-contributor-probe==0",\n    { include-group',
            1,
        )
    )
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "UV_NO_SYNC": "0",
        "GITHUB_ENV": str(directory / "github-environment"),
    }
    sync = subprocess.run(
        ["uv", "sync", "--locked", "--dev", "--python", sys.executable],
        cwd=directory,
        env={**settings, "UV_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )
    assert sync.returncode != 0
    (directory / "failed-development.stdout").write_text(sync.stdout)
    (directory / "failed-development.stderr").write_text(sync.stderr)
    return settings


@pytest.mark.parametrize("policy_location", ["inherited", "relative-checkout"])
def test_metadata_inventory_failure_cannot_suppress_an_installed_checker(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit, monkeypatch, policy_location
):
    _copy_audit_inputs(candidate_dir, tmp_path)
    producer = tmp_path / "scripts/ci/candidate.py"
    original = producer.read_text()
    producer.write_text(
        original.replace(
            '"freeze",',
            '"freeze", *(["--invalid-inventory-option"] if '
            'destination.name == "build-checks-requirements.txt" else []),',
            1,
        )
    )
    policy = pinned_dependency_audit
    if policy_location == "relative-checkout":
        checkout = tmp_path / "policy-checkout"
        relative = ".audit-policy/scripts/dependency_audit.py"
        destination = checkout / relative
        destination.parent.mkdir(parents=True)
        shutil.copy2(pinned_dependency_audit.resolve(), destination)
        with monkeypatch.context() as context:
            context.chdir(checkout)
            context.setenv("ML4T_DEPENDENCY_AUDIT_SCRIPT", relative)
            policy = _pinned_script(
                "ML4T_DEPENDENCY_AUDIT_SCRIPT", relative, DEPENDENCY_POLICY_DIGEST
            )
    jobs = _workflow("ci.yml")["jobs"]
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(policy),
    }

    execute = partial(_run_workflow_step, jobs, tmp_path, bash_executable, settings)

    execute("build-candidate", "Install build checks", 0, "checker-install")
    execute("build-candidate", "Export metadata checker inventory", 2, "checker-inventory-failure")
    execute("build-candidate", "Verify package metadata", 0, "available-metadata-check")
    _stage_canonical_build_inputs(tmp_path)
    execute(
        "dependency-audit",
        "Audit metadata checker dependencies strictly",
        2,
        "strict-missing-inventory",
    )
    assert (tmp_path / "audit-reports/build-checks-resolution.status").read_text().strip() != "0"
    producer.write_text(original)
    execute("build-candidate", "Export metadata checker inventory", 0, "checker-inventory-restored")
    _stage_canonical_build_inputs(tmp_path)
    execute(
        "dependency-audit",
        "Audit metadata checker dependencies strictly",
        0,
        "strict-complete-inventory",
    )
    report = json.loads((tmp_path / "audit-reports/build-checks.json").read_text())
    assert any(item["name"] == "twine" for item in report["dependencies"])


def test_canonical_audits_survive_a_broken_contributor_dependency(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_source_and_installed_inputs(candidate_dir, tmp_path)
    settings = _break_contributor_environment(tmp_path)
    interpreter = subprocess.check_output(["uv", "python", "find", "3.12"], text=True).strip()
    settings["UV_PYTHON"] = interpreter
    jobs = _workflow("ci.yml")["jobs"]
    commands = [
        next(step["run"] for step in jobs["build-candidate"]["steps"] if step.get("name") == name)
        for name in (
            "Install build checks",
            "Export metadata checker inventory",
            "Build candidate",
            "Verify package metadata",
        )
    ]
    for index, command in enumerate(commands):
        command = command.replace("${{ steps.setup-python.outputs.python-path }}", interpreter)
        result = subprocess.run(
            [bash_executable, "-e", "-c", command],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        (tmp_path / f"canonical-{index}.stdout").write_text(result.stdout)
        (tmp_path / f"canonical-{index}.stderr").write_text(result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    _stage_canonical_build_inputs(tmp_path)
    for name in (
        "Audit metadata checker dependencies strictly",
        "Audit canonical build dependencies strictly",
        "Audit default runtime dependencies strictly",
        "Audit supported minimum dependencies",
    ):
        command = next(
            step["run"] for step in jobs["dependency-audit"]["steps"] if step.get("name") == name
        )
        result = subprocess.run(
            [bash_executable, "-e", "-c", command],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        label = name.lower().replace(" ", "-")
        (tmp_path / f"{label}.stdout").write_text(result.stdout)
        (tmp_path / f"{label}.stderr").write_text(result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    for profile in ("build-checks", "build", "build-sdist", "runtime", "minimum"):
        report = json.loads((tmp_path / f"audit-reports/{profile}.json").read_text())
        assert report["dependencies"]
        assert all(
            not item["vulns"] and not item.get("skip_reason") for item in report["dependencies"]
        )


def test_native_artifact_checks_survive_a_broken_contributor_dependency(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_source_and_installed_inputs(candidate_dir, tmp_path)
    settings = _break_contributor_environment(tmp_path)
    steps = _workflow("ci.yml")["jobs"]["stable-platform"]["steps"]
    for name in [
        "Rebuild wheel",
        "Test installed candidate",
        "Audit native build dependencies strictly",
    ]:
        command = next(step["run"] for step in steps if step.get("name") == name)
        command = command.replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
        result = subprocess.run(
            [bash_executable, "-e", "-c", command],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        label = name.lower().replace(" ", "-")
        (tmp_path / f"{label}.stdout").write_text(result.stdout)
        (tmp_path / f"{label}.stderr").write_text(result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    profiles = json.loads((tmp_path / "audit-reports/installed-profiles.json").read_text())
    assert profiles == {"core": "success", "full": "success"}


def test_installed_tool_resolution_cannot_change_audited_runtime_versions(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_installed_inputs(candidate_dir, tmp_path)
    producer = tmp_path / "scripts/ci/test_wheel.py"
    original = producer.read_text()
    producer.write_text(original.replace('"pytest>=9.0.3",', '"pytest>=9.0.3", "numpy==2.3.4",', 1))
    marker = tmp_path / "tested-numpy.txt"
    test = tmp_path / "tests/test_types.py"
    test.write_text(
        test.read_text() + "\ndef test_record_the_runtime_version_under_contract():\n"
        "    import numpy\n    from pathlib import Path\n"
        f"    Path({str(marker)!r}).write_text(numpy.__version__)\n"
    )
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"]["stable-platform"]["steps"]
        if step.get("name") == "Test installed candidate"
    ).replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / "runtime-drift.stdout").write_text(result.stdout)
    (tmp_path / "runtime-drift.stderr").write_text(result.stderr)
    assert result.returncode != 0, (
        "tools changed tested numpy to " + marker.read_text() + " after runtime export"
    )
    producer.write_text(original)
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / "runtime-preserved.stdout").write_text(result.stdout)
    (tmp_path / "runtime-preserved.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    requirements = (
        (tmp_path / "audit-reports/runtime-core-requirements.txt").read_text().splitlines()
    )
    assert f"numpy=={marker.read_text()}" in requirements
    tools = (tmp_path / "audit-reports/tooling/test-tools-core-requirements.txt").read_text()
    assert "pytest==" in tools and "numpy==" not in tools
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"]["stable-platform"]["steps"]
        if step.get("name") == "Audit installed test tooling strictly"
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for profile in ("core", "all"):
        report = json.loads((tmp_path / f"audit-reports/test-tools-{profile}.json").read_text())
        assert report["dependencies"]
        assert all(
            not item["vulns"] and not item.get("skip_reason") for item in report["dependencies"]
        )


@pytest.mark.parametrize("mode", ["full", "integration"])
def test_installed_optional_contracts_and_inventory_survive_a_core_failure(
    candidate_dir, tmp_path, bash_executable, mode
):
    _copy_installed_inputs(candidate_dir, tmp_path)
    core_test = tmp_path / "tests/test_types.py"
    core_test.write_text(
        core_test.read_text() + "\ndef test_core_contract_cannot_require_optional_polars():\n"
        "    import polars\n    assert polars.__version__\n"
    )
    marker = tmp_path / "optional-contract-executed.txt"
    optional_test = tmp_path / "tests/test_integration_surfaces.py"
    optional_test.write_text(
        optional_test.read_text() + "\ndef test_optional_contract_still_executes():\n"
        "    from pathlib import Path\n"
        f"    Path({str(marker)!r}).write_text('complete')\n"
    )
    job = "stable-platform" if mode == "full" else "python-prerelease"
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"][job]["steps"]
        if step.get("name")
        in {"Test installed candidate", "Test installed core and integration candidate"}
    ).replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, "the core contract failure must remain blocking"
    assert "No module named 'polars'" in result.stdout + result.stderr
    assert marker.is_file(), "core failure suppressed independent optional contracts"
    reports = tmp_path / "audit-reports"
    extra = "all" if mode == "full" else "integration"
    inventory = (reports / f"runtime-{extra}-requirements.txt").read_text()
    assert "polars==" in inventory and "ml4t-specs==" in inventory
    assert "pytest==" not in inventory and "pip-audit==" not in inventory
    profiles = json.loads((reports / "installed-profiles.json").read_text())
    assert profiles["core"] == "failure"
    assert profiles[mode] == "success"


@pytest.mark.parametrize("mode", ["full", "integration"])
def test_installed_contracts_run_after_inventory_failure_and_still_block_the_profile(
    candidate_dir, tmp_path, bash_executable, mode
):
    _copy_installed_inputs(candidate_dir, tmp_path)
    producer = tmp_path / "scripts/ci/candidate.py"
    original = producer.read_text()
    producer.write_text(original.replace('"freeze",', '"freeze", "--invalid-inventory-option",', 1))
    markers = {}
    for profile, name in (("core", "test_types.py"), (mode, "test_integration_surfaces.py")):
        marker = tmp_path / f"{profile}-contracts-executed.txt"
        markers[profile] = marker
        path = tmp_path / "tests" / name
        path.write_text(
            path.read_text() + "\ndef test_installed_contract_runs_despite_inventory_failure():\n"
            "    import sys\n"
            "    from pathlib import Path\n"
            f"    if Path(sys.prefix).name == {profile!r}:\n"
            f"        Path({str(marker)!r}).write_text('complete')\n"
        )
    job = "stable-platform" if mode == "full" else "python-prerelease"
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"][job]["steps"]
        if step.get("name")
        in {"Test installed candidate", "Test installed core and integration candidate"}
    ).replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "UV_PYTHON": sys.executable},
        capture_output=True,
        text=True,
    )
    (tmp_path / "inventory-failure.stdout").write_text(result.stdout)
    (tmp_path / "inventory-failure.stderr").write_text(result.stderr)
    assert result.returncode != 0, "inventory failure must remain blocking"
    assert "--invalid-inventory-option" in result.stdout + result.stderr
    for profile, marker in markers.items():
        assert marker.is_file(), f"inventory failure suppressed installed {profile} contracts"
    reports = tmp_path / "audit-reports"
    profiles = json.loads((reports / "installed-profiles.json").read_text())
    assert profiles == {"core": "failure", mode: "failure"}
    assert not list(reports.glob("runtime-*-requirements.txt"))
    phase = "installed" if mode == "full" else "installed-integration"
    assert (reports / f"{phase}-resolution.status").read_text().strip() != "0"


@pytest.mark.parametrize("failure", ["runtime", "tested", "drift"])
def test_runtime_inventory_failure_cannot_suppress_independent_tooling_audits(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit, failure
):
    _copy_installed_inputs(candidate_dir, tmp_path)
    if failure == "drift":
        producer = tmp_path / "scripts/ci/test_wheel.py"
        original = producer.read_text()
        producer.write_text(
            original.replace(
                "        _inventory(python, tested_inventory)",
                '        _run(["uv", "pip", "install", "--python", str(python), "numpy==2.3.4"])\n'
                "        _inventory(python, tested_inventory)",
                1,
            )
        )
    else:
        producer = tmp_path / "scripts/ci/candidate.py"
        original = producer.read_text()
        producer.write_text(
            original.replace(
                '"freeze",',
                '"freeze", *( ["--invalid-inventory-option"] if '
                f'destination.name.startswith("{failure}-") else []),',
                1,
            )
        )
    steps = _workflow("ci.yml")["jobs"]["stable-platform"]["steps"]
    command = next(step["run"] for step in steps if step.get("name") == "Test installed candidate")
    command = command.replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    installed = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / f"{failure}-inventory.stdout").write_text(installed.stdout)
    (tmp_path / f"{failure}-inventory.stderr").write_text(installed.stderr)
    assert installed.returncode != 0, "runtime inventory defects must remain blocking"
    reason = (
        "tooling changed the exported runtime"
        if failure == "drift"
        else "--invalid-inventory-option"
    )
    assert reason in installed.stdout + installed.stderr
    reports = tmp_path / "audit-reports"
    for profile in ("core", "all"):
        inventory = reports / f"tooling/test-tools-{profile}-requirements.txt"
        assert inventory.is_file(), (
            "runtime inventory failure suppressed available tooling inventory"
        )
        assert "pytest==" in inventory.read_text()
    command = next(
        step["run"] for step in steps if step.get("name") == "Audit installed test tooling strictly"
    )
    audited = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / f"{failure}-tooling-audit.stdout").write_text(audited.stdout)
    (tmp_path / f"{failure}-tooling-audit.stderr").write_text(audited.stderr)
    assert audited.returncode == 0, audited.stdout + audited.stderr
    for profile in ("core", "all", "renderer"):
        report = json.loads((reports / f"test-tools-{profile}.json").read_text())
        assert report["dependencies"]
        assert (reports / f"test-tools-{profile}.status").read_text().strip() == "0"


def test_prerelease_candidate_executes_installed_integration_contracts(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_installed_inputs(candidate_dir, tmp_path)
    marker = tmp_path / "integration-executed.json"
    test = tmp_path / "tests/test_integration_surfaces.py"
    original = test.read_text()
    probe = (
        "\ndef test_prerelease_installed_integration_probe():\n"
        "    import json\n"
        "    from ml4t.models import ResultsFrame, backtest_datafeed_inputs\n"
        "    frame = ResultsFrame(columns=('asset',), rows=(('A',),))\n"
        "    assert frame.to_polars().to_dicts() == [{'asset': 'A'}]\n"
        "    from ml4t.specs.market_data import FeedSpec\n"
        "    handoff = backtest_datafeed_inputs(prices_path='prices.parquet',\n"
        "        schema=FeedSpec(time_contract_version=2, calendar=None))\n"
        "    assert FeedSpec.from_mapping(handoff.feed_spec).resolve_calendar() is None\n"
        f"    Path({str(marker)!r}).write_text(json.dumps(handoff.feed_spec))\n"
    )
    test.write_text(original + probe)
    steps = _workflow("ci.yml")["jobs"]["python-prerelease"]["steps"]
    command = next(
        step["run"]
        for step in steps
        if step.get("name")
        in {"Test installed core candidate", "Test installed core and integration candidate"}
    ).replace("${{ steps.setup-python.outputs.python-path }}", sys.executable)
    environment = {**os.environ, "UV_PYTHON": sys.executable}
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.is_file(), "prerelease qualification skipped installed integration contracts"
    reports = tmp_path / "audit-reports"
    core = (reports / "runtime-core-requirements.txt").read_text()
    integration = (reports / "runtime-integration-requirements.txt").read_text()
    assert "ml4t-specs==" not in core and "polars==" not in core
    assert "ml4t-specs==" in integration and "polars==" in integration
    assert "torch==" not in integration
    test.write_text(
        original + probe.replace("frame.to_polars()", "frame.to_polars(unexpected=True)")
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "unexpected" in result.stdout + result.stderr
    test.write_text(original)
    core_test = tmp_path / "tests/test_types.py"
    core_test.write_text(
        core_test.read_text() + "\ndef test_core_api_requires_no_integration_extra():\n"
        "    import polars\n"
        "    assert polars.__version__\n"
    )
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, "core contracts ran only with optional integration packages"
    assert "No module named 'polars'" in result.stdout + result.stderr
    core_audit = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"]["stable-platform"]["steps"]
        if step.get("name") == "Audit installed runtime dependencies strictly"
    )
    subprocess.run(
        [bash_executable, "-e", "-c", core_audit],
        cwd=tmp_path,
        env=environment,
        check=True,
    )
    report = json.loads((reports / "runtime-core.json").read_text())
    assert report["dependencies"]
    assert (reports / "runtime-core.status").read_text().strip() == "0"


@pytest.mark.parametrize(
    "job_name", ["stable-platform", "mps-smoke", "cuda-qualification", "python-prerelease"]
)
def test_optional_runtime_reports_existing_findings_but_blocks_new_and_release_findings(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit, job_name
):
    from scripts.ci import candidate

    profile = "runtime-integration" if job_name == "python-prerelease" else "runtime-all"
    interpreter = subprocess.check_output(["uv", "python", "find", "3.12"], text=True).strip()
    _copy_audit_inputs(candidate_dir, tmp_path)
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    environment = tmp_path / "runtime"
    subprocess.run(["uv", "venv", str(environment), "--python", interpreter], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(environment),
            "numpy<2.6",
            "Jinja2==3.1.5",
            "htmlmin==0.1.12",
        ],
        check=True,
    )
    reports = tmp_path / "audit-reports"
    candidate.freeze_requirements(reports / f"{profile}-requirements.txt", str(environment))
    core = tmp_path / "core"
    subprocess.run(["uv", "venv", str(core), "--python", interpreter], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(core), "numpy<2.6"], check=True)
    candidate.freeze_requirements(reports / "runtime-core-requirements.txt", str(core))
    baseline = tmp_path / ".audit-base/pyproject.toml"
    baseline.parent.mkdir()
    metadata = (
        '[project]\nname="ml4t-models"\nversion="0.0.0"\ndependencies=["numpy<2.6"]\n'
        '[project.optional-dependencies]\nall=["Jinja2==3.1.5", "htmlmin==0.1.12"]\n'
        'integration=["Jinja2==3.1.5", "htmlmin==0.1.12"]\n'
        '[build-system]\nrequires=[]\nbuild-backend="unavailable_backend_must_not_execute"\n'
    )
    baseline.write_text(metadata)
    job = _workflow("ci.yml")["jobs"][job_name]
    command = "\n".join(
        step["run"]
        for step in job["steps"]
        if step.get("name")
        in {
            "Audit installed runtime dependencies strictly",
            "Audit installed optional runtime",
            "Audit installed hardware runtime strictly",
            "Audit hardware core runtime strictly",
            "Audit installed optional hardware runtime",
            "Audit prerelease core runtime strictly",
            "Audit prerelease integration runtime strictly",
            "Audit prerelease optional integration runtime",
        }
    )
    env = {
        **os.environ,
        "UV_PYTHON": interpreter,
        "BASE_SHA": "a" * 40,
        "GITHUB_EVENT_NAME": "pull_request",
        "RELEASE_VERSION": "",
        "HARDWARE_ENVIRONMENT": str(environment),
    }

    def audit(expected):
        env["BASE_SHA"] = _commit_audit_baseline(baseline.parent)
        hardware_core = tmp_path / ".hardware-core"
        if hardware_core.exists():
            shutil.rmtree(hardware_core)
        result = subprocess.run(
            [bash_executable, "-e", "-c", command],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == expected, result.stdout + result.stderr

    audit(2)
    resolution = (reports / f"{profile}-base-resolution.stderr").read_text()
    assert "htmlmin" in resolution and "building from source is" in resolution
    assert "disabled" in resolution
    subprocess.run(["uv", "pip", "uninstall", "--python", str(environment), "htmlmin"], check=True)
    candidate.freeze_requirements(reports / f"{profile}-requirements.txt", str(environment))
    metadata = metadata.replace(', "htmlmin==0.1.12"', "")
    baseline.write_text(metadata)
    audit(0)
    assert (reports / f"{profile}-decision.status").read_text().strip() == "0"
    assert (reports / f"{profile}-decision.stderr").is_file()
    decision = (reports / f"{profile}-decision.jsonl").read_text()
    assert "report: existing optional finding" in decision
    assert '"package": "jinja2"' in decision
    baseline.write_text(metadata.replace("3.1.5", "3.1.6"))
    audit(1)
    assert (reports / f"{profile}-decision.status").read_text().strip() == "1"
    assert "block: new finding" in (reports / f"{profile}-decision.jsonl").read_text()
    script = tmp_path / "scripts/ci/dependency_audit.sh"
    original_script = script.read_text()
    script.write_text(original_script.replace("    --candidate ", "    --invalid-candidate ", 1))
    audit(2)
    assert (reports / f"{profile}-decision.status").read_text().strip() == "2"
    assert "--candidate" in (reports / f"{profile}-decision.stderr").read_text()
    script.write_text(original_script)
    baseline.write_text(metadata)
    env["RELEASE_VERSION"] = "0.1.6"
    audit(1)
    env["RELEASE_VERSION"] = ""
    baseline.write_text(
        metadata.replace('dependencies=["numpy<2.6"]', 'dynamic=["dependencies"]').replace(
            'build-backend="unavailable_backend_must_not_execute"',
            'build-backend="poisoned_backend"\nbackend-path=["."]',
        )
    )
    marker = baseline.parent / "backend-executed"
    (baseline.parent / "poisoned_backend.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('unexpected backend execution')\n"
        "raise RuntimeError('baseline backend must not run')\n"
    )
    subprocess.run(["git", "-C", str(baseline.parent), "add", "poisoned_backend.py"], check=True)
    audit(2)
    assert not marker.exists()
    diagnostic = (reports / f"{profile}-base-resolution.stderr").read_text()
    assert "requires static dependency metadata" in diagnostic


def _commit_audit_baseline(baseline):
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main", str(baseline)], check=True)
    inputs = [name for name in ("pyproject.toml", "uv.lock") if (baseline / name).is_file()]
    subprocess.run(["git", "-C", str(baseline), "add", *inputs], check=True)
    changed = subprocess.run(["git", "-C", str(baseline), "diff", "--cached", "--quiet"])
    if changed.returncode:
        subprocess.run(
            [
                "git",
                "-C",
                str(baseline),
                "-c",
                "user.name=CI test",
                "-c",
                "user.email=ci@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "Create trusted dependency audit inputs",
            ],
            check=True,
        )
    return subprocess.check_output(
        ["git", "-C", str(baseline), "rev-parse", "HEAD"], text=True
    ).strip()


@pytest.mark.parametrize("optional", [False, True])
def test_failed_comparison_input_keeps_the_independent_scan_and_blocks_comparison(
    tmp_path, bash_executable, pinned_dependency_audit, optional
):
    from scripts.ci import candidate

    _copy_audit_inputs(None, tmp_path)
    metadata = (
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        f'dependencies=["numpy=={np.__version__}"]\n'
        '[project.optional-dependencies]\ndocs=[]\nall=["Jinja2==3.1.6"]\n'
        "[dependency-groups]\ndev=[]\n"
    )
    (tmp_path / "pyproject.toml").write_text(metadata)
    subprocess.run(
        ["uv", "lock", "--project", str(tmp_path), "--python", sys.executable], check=True
    )
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(tmp_path / name, baseline / name)
    base_sha = _commit_audit_baseline(baseline)
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "remote",
            "add",
            "origin",
            "http://127.0.0.1:1/unavailable.git",
        ],
        check=True,
    )
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    reports = tmp_path / "audit-reports"
    script = str(tmp_path / "scripts/ci/dependency_audit.sh")
    command = [bash_executable, script]
    profile = "runtime-all-candidate" if optional else "candidate"
    if optional:
        environment = tmp_path / "runtime"
        subprocess.run(["uv", "venv", str(environment), "--python", sys.executable], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(environment),
                f"numpy=={np.__version__}",
                "Jinja2==3.1.6",
            ],
            check=True,
        )
        requirements = reports / "runtime-all-requirements.txt"
        candidate.freeze_requirements(requirements, str(environment))
        command += ["--optional", "runtime-all", str(requirements)]
    output = tmp_path / "base-output.txt"
    output.write_text("")
    env = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "RELEASE_VERSION": "",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/develop",
        "BASE_SHA": "",
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "GITHUB_RUN_ATTEMPT": "1",
    }
    Path(env["RUNNER_TEMP"]).mkdir()
    selection = subprocess.run(
        [bash_executable, script, "--base"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert selection.returncode != 0 and not output.read_text()
    (reports / "failed-base-selection.stderr").write_text(selection.stderr)
    (reports / "failed-base-selection.status").write_text(str(selection.returncode))
    env["BASE_SHA"] = ""
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    for suffix, value in (
        ("stdout", result.stdout),
        ("stderr", result.stderr),
        ("status", str(result.returncode)),
    ):
        (reports / f"unavailable-baseline-{profile}.{suffix}").write_text(value)
    assert result.returncode != 0, (
        "a missing baseline must not turn comparison into an allowed scan"
    )
    report_path = reports / f"{profile}.json"
    assert report_path.is_file(), (
        "baseline failure suppressed the independently available candidate"
    )
    report = json.loads(report_path.read_text())
    assert report["dependencies"]
    assert (reports / f"{profile}.status").read_text().strip() == "0"
    assert result.returncode == 2, result.stdout + result.stderr
    shutil.copy2(report_path, reports / f"{profile}-before-valid-base.json")
    subprocess.run(
        ["git", "-C", str(tmp_path), "remote", "set-url", "origin", str(baseline)], check=True
    )
    env["BASE_SHA"] = base_sha
    selection = subprocess.run(
        [bash_executable, script, "--base"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert selection.returncode == 0, selection.stdout + selection.stderr
    env["BASE_SHA"] = output.read_text().strip().removeprefix("sha=")
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    decision = "runtime-all-decision.jsonl" if optional else "decision.jsonl"
    assert (reports / decision).is_file()
    base_profile = "runtime-all-base" if optional else "base"
    base_report = reports / f"{base_profile}.json"
    shutil.copy2(base_report, reports / f"{base_profile}-before-candidate-failure.json")
    base_report.unlink()
    if optional:
        requirements.unlink()
    else:
        (tmp_path / "pyproject.toml").write_text(
            metadata.replace("dev=[]", 'dev=["missing-ci-contributor-probe==0"]')
        )
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    for suffix, value in (
        ("stdout", result.stdout),
        ("stderr", result.stderr),
        ("status", str(result.returncode)),
    ):
        (reports / f"unavailable-candidate-{profile}.{suffix}").write_text(value)
    assert result.returncode == 2, result.stdout + result.stderr
    assert base_report.is_file(), (
        "candidate resolution failure suppressed the trusted baseline scan"
    )
    baseline_report = json.loads(base_report.read_text())
    assert baseline_report["dependencies"]
    assert (reports / f"{base_profile}.status").read_text().strip() == "0"
    assert (reports / decision.replace(".jsonl", ".status")).read_text().strip() == "2"
    assert "invalid audit inputs" in (reports / decision.replace(".jsonl", ".stderr")).read_text()
    if optional:
        candidate.freeze_requirements(requirements, str(environment))
    else:
        (tmp_path / "pyproject.toml").write_text(metadata)
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_installed_renderer_dependencies_cannot_escape_strict_auditing(
    tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_source_and_installed_inputs(None, tmp_path)
    project = tmp_path / "pyproject.toml"
    metadata = project.read_text()
    command = [
        sys.executable,
        "scripts/ci/test_wheel.py",
        "candidate",
        "--python-version",
        sys.executable,
        "--mode",
        "core",
        "--audit-dir",
        "audit-reports",
    ]
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    for version, expected in (("3.1.5", 1), ("3.1.6", 0)):
        project.write_text(metadata.replace("docs = [", f'docs = ["Jinja2=={version}",', 1))
        subprocess.run(
            [
                sys.executable,
                "scripts/ci/candidate.py",
                "build",
                "candidate",
                "--python",
                sys.executable,
            ],
            cwd=tmp_path,
            env=settings,
            check=True,
        )
        result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
        (tmp_path / f"renderer-{version}.stdout").write_text(result.stdout)
        (tmp_path / f"renderer-{version}.stderr").write_text(result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        audit = subprocess.run(
            [
                bash_executable,
                "scripts/ci/dependency_audit.sh",
                "--test-tools",
                "audit-reports/tooling",
                "core",
            ],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        (tmp_path / f"renderer-audit-{version}.stdout").write_text(audit.stdout)
        (tmp_path / f"renderer-audit-{version}.stderr").write_text(audit.stderr)
        assert audit.returncode == expected, (
            "actual renderer dependency escaped the strict gate: " + audit.stdout + audit.stderr
        )
        inventory = (
            tmp_path / "audit-reports/tooling/test-tools-renderer-requirements.txt"
        ).read_text()
        assert f"jinja2=={version}" in inventory.lower()
        report = json.loads((tmp_path / "audit-reports/test-tools-renderer.json").read_text())
        dependency = next(item for item in report["dependencies"] if item["name"] == "jinja2")
        assert bool(dependency["vulns"]) == bool(expected)
        assert (tmp_path / "audit-reports/test-tools-core.status").read_text().strip() == "0"


@pytest.mark.parametrize("failure", ["smoke", "install"])
def test_core_failure_cannot_suppress_the_renderer_dependency_audit(
    tmp_path, bash_executable, pinned_dependency_audit, failure
):
    _copy_source_and_installed_inputs(None, tmp_path)
    marker = tmp_path / "src/ml4t/models/py.typed"
    original = marker.read_bytes()
    project = tmp_path / "pyproject.toml"
    metadata = project.read_text()
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    command = [
        sys.executable,
        "scripts/ci/test_wheel.py",
        "candidate",
        "--python-version",
        "3.13" if failure == "install" else sys.executable,
        "--mode",
        "core",
        "--audit-dir",
        "audit-reports",
    ]
    for missing in (True, False):
        if missing and failure == "smoke":
            marker.unlink()
        elif missing:
            project.write_text(
                metadata.replace(
                    "dependencies = [",
                    "dependencies = [\n    \"missing-ci-core-probe==0; python_version == '3.13'\",",
                    1,
                )
            )
        else:
            marker.write_bytes(original)
            project.write_text(metadata)
        subprocess.run(
            [sys.executable, "scripts/ci/candidate.py", "build", "candidate"],
            cwd=tmp_path,
            env=settings,
            check=True,
        )
        result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
        label = "missing-marker" if missing else "restored-marker"
        (tmp_path / f"core-smoke-{label}.stdout").write_text(result.stdout)
        (tmp_path / f"core-smoke-{label}.stderr").write_text(result.stderr)
        assert (result.returncode != 0) == missing, result.stdout + result.stderr
        if missing and failure == "smoke":
            assert "AssertionError" in result.stderr, result.stderr
        elif missing:
            assert "missing-ci-core-probe" in result.stderr, result.stderr
        inventory = tmp_path / "audit-reports/tooling/test-tools-renderer-requirements.txt"
        assert inventory.is_file(), "core smoke failure suppressed the renderer inventory"
        assert "mkdocs==" in inventory.read_text().lower()
        audit = subprocess.run(
            [
                bash_executable,
                "scripts/ci/dependency_audit.sh",
                "--test-tools",
                "audit-reports/tooling",
                "core",
            ],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        (tmp_path / f"core-smoke-audit-{label}.stdout").write_text(audit.stdout)
        (tmp_path / f"core-smoke-audit-{label}.stderr").write_text(audit.stderr)
        expected = 2 if missing and failure == "install" else 0
        assert audit.returncode == expected, audit.stdout + audit.stderr
        reports = tmp_path / "audit-reports"
        assert (reports / "test-tools-renderer.status").read_text().strip() == "0"
        assert json.loads((reports / "test-tools-renderer.json").read_text())["dependencies"]


def test_tooling_audit_includes_a_dependency_already_installed_by_optional_runtime(
    tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_source_and_installed_inputs(None, tmp_path)
    project = tmp_path / "pyproject.toml"
    metadata = project.read_text()
    settings = {**os.environ, "UV_PYTHON": sys.executable}
    for version, expected in (("3.1.5", 1), ("3.1.6", 0)):
        project.write_text(metadata.replace("all = [", f'all = ["Jinja2=={version}",', 1))
        subprocess.run(
            [
                sys.executable,
                "scripts/ci/candidate.py",
                "build",
                "candidate",
                "--python",
                sys.executable,
            ],
            cwd=tmp_path,
            env=settings,
            check=True,
        )
        installed = subprocess.run(
            [
                sys.executable,
                "scripts/ci/test_wheel.py",
                "candidate",
                "--python-version",
                sys.executable,
                "--mode",
                "full",
                "--audit-dir",
                "audit-reports",
            ],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        (tmp_path / f"shared-runtime-{version}.stdout").write_text(installed.stdout)
        (tmp_path / f"shared-runtime-{version}.stderr").write_text(installed.stderr)
        assert installed.returncode == 0, installed.stdout + installed.stderr
        runtime = (tmp_path / "audit-reports/runtime-all-requirements.txt").read_text()
        assert f"jinja2=={version}" in runtime.lower()
        audit = subprocess.run(
            [
                bash_executable,
                "scripts/ci/dependency_audit.sh",
                "--test-tools",
                "audit-reports/tooling",
                "full",
            ],
            cwd=tmp_path,
            env=settings,
            capture_output=True,
            text=True,
        )
        (tmp_path / f"shared-tooling-audit-{version}.stdout").write_text(audit.stdout)
        (tmp_path / f"shared-tooling-audit-{version}.stderr").write_text(audit.stderr)
        assert audit.returncode == expected, (
            "tooling shared an optional runtime dependency without a strict audit: "
            + audit.stdout
            + audit.stderr
        )
        report = json.loads((tmp_path / "audit-reports/test-tools-all.json").read_text())
        dependency = next(item for item in report["dependencies"] if item["name"] == "jinja2")
        assert dependency["version"] == version
        assert bool(dependency["vulns"]) == bool(expected)


def test_trusted_scanner_cannot_reuse_site_packages_left_in_the_checkout(
    tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_audit_inputs(None, tmp_path)
    scanner = tmp_path / ".venv-audit-scanner"
    subprocess.run(["uv", "venv", str(scanner), "--python", sys.executable], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(scanner), "pip-audit"], check=True)
    site = Path(
        subprocess.check_output(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                str(scanner),
                "python",
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    marker = tmp_path / "checkout-scanner-executed"
    injection = site / "checkout_probe.pth"
    injection.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n")
    requirements = tmp_path / "requirements.txt"
    runner = tmp_path / "runner"
    runner.mkdir()
    for requirement, expected in (("packaging==25.0", 0), ("Jinja2==3.1.5", 1)):
        requirements.write_text(requirement + "\n")
        result = subprocess.run(
            [
                bash_executable,
                "scripts/ci/dependency_audit.sh",
                "--strict",
                "runtime",
                str(requirements),
            ],
            cwd=tmp_path,
            env={**os.environ, "UV_PYTHON": sys.executable, "RUNNER_TEMP": str(runner)},
            capture_output=True,
            text=True,
        )
        (tmp_path / f"checkout-scanner-{expected}.stdout").write_text(result.stdout)
        (tmp_path / f"checkout-scanner-{expected}.stderr").write_text(result.stderr)
        assert result.returncode == expected, result.stdout + result.stderr
        assert (tmp_path / "audit-reports/runtime.status").read_text().strip() == str(expected)
        report = json.loads((tmp_path / "audit-reports/runtime.json").read_text())
        assert len(report["dependencies"]) == 1
        assert bool(report["dependencies"][0]["vulns"]) == bool(expected)
        assert not marker.exists(), "trusted audit executed checkout scanner site-packages"
        assert not list(runner.iterdir()), "audit left its temporary scanner environment behind"
        assert injection.is_file(), "audit modified preexisting checkout state"


def test_develop_audit_baseline_stays_pinned_when_main_advances(tmp_path, bash_executable):
    remote = tmp_path / "remote"
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main", str(remote)], check=True)
    subprocess.run(["git", "-C", str(remote), "config", "user.name", "CI test"], check=True)
    subprocess.run(
        ["git", "-C", str(remote), "config", "user.email", "ci@example.invalid"], check=True
    )

    def commit(value):
        (remote / "requirements.txt").write_text(value)
        subprocess.run(["git", "-C", str(remote), "add", "requirements.txt"], check=True)
        subprocess.run(["git", "-C", str(remote), "commit", "--quiet", "-m", value], check=True)
        return subprocess.check_output(
            ["git", "-C", str(remote), "rev-parse", "HEAD"], text=True
        ).strip()

    first = commit("numpy==2.3.4")
    working = tmp_path / "working"
    subprocess.run(["git", "clone", "--quiet", str(remote), str(working)], check=True)
    output = working / "github-output"
    output.write_text("")
    script = str(ROOT / "scripts/ci/dependency_audit.sh")
    settings = {
        **os.environ,
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/develop",
        "BASE_SHA": first,
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path / "runner-first"),
        "GITHUB_RUN_ATTEMPT": "1",
    }

    def select():
        result = subprocess.run(
            [bash_executable, script, "--base"],
            cwd=working,
            env=settings,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return output.read_text().splitlines()[-1].removeprefix("sha=")

    assert select() == first
    second = commit("numpy==2.5.5")
    assert second != first
    settings["GITHUB_RUN_ATTEMPT"] = "2"
    assert select() == first, "a later job or attempt selected a different live main baseline"
    retained = Path(settings["RUNNER_TEMP"]) / "ml4t-audit-baseline/trusted-base.sha"
    assert retained.read_text().strip() == first
    restored = tmp_path / "restored-attempt"
    subprocess.run(["git", "clone", "--quiet", str(remote), str(restored)], check=True)
    restored_snapshot = tmp_path / "runner-restored/ml4t-audit-baseline/trusted-base.sha"
    restored_snapshot.parent.mkdir(parents=True)
    shutil.copy2(retained, restored_snapshot)
    working, retained = restored, restored_snapshot
    settings["RUNNER_TEMP"] = str(restored_snapshot.parent.parent)
    output = restored / "github-output"
    settings["GITHUB_OUTPUT"] = str(output)
    assert select() == first, "a new attempt changed the event predecessor"
    assert (working / "audit-reports/trusted-base.sha").read_text().strip() == first
    subprocess.run(
        [
            "git",
            "-C",
            str(working),
            "remote",
            "set-url",
            "origin",
            "http://127.0.0.1:1/unavailable.git",
        ],
        check=True,
    )
    assert select() == first, "event predecessor selection must not consult the live remote"
    retained.write_text("invalid snapshot\n")
    result = subprocess.run(
        [bash_executable, script, "--base"],
        cwd=working,
        env=settings,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text().splitlines()[-1] == "sha=" + first
    assert retained.read_text().strip() == first


@pytest.mark.parametrize("failure", ["install", "render", "execute", "extract"])
def test_core_contracts_and_typing_survive_a_failed_quickstart(candidate_dir, tmp_path, failure):
    from scripts.ci import candidate

    _copy_source_and_installed_inputs(candidate_dir, tmp_path)
    marker = tmp_path / "core-contracts-executed.txt"
    types_marker = tmp_path / "core-consumer-typing-executed.txt"
    test = tmp_path / "tests/test_types.py"
    test.write_text(
        test.read_text() + "\ndef test_record_core_contract_execution():\n"
        "    import sys\n    from pathlib import Path\n"
        f"    if Path(sys.prefix).name == 'core':\n        Path({str(marker)!r}).write_text('complete')\n"
    )
    producer = tmp_path / "scripts/ci/test_wheel.py"
    original = producer.read_text()
    producer.write_text(
        original.replace(
            "    _check_consumer_types(test_python, consumer, root)",
            "    _check_consumer_types(test_python, consumer, root)\n"
            f"    if mode == 'core':\n        Path({str(types_marker)!r}).write_text('complete')",
            1,
        )
    )
    project = tmp_path / "pyproject.toml"
    readme = tmp_path / "README.md"
    config = tmp_path / "mkdocs.yml"
    quickstart = tmp_path / "docs/getting-started/quickstart.md"
    originals = {path: path.read_text() for path in (project, readme, config, quickstart)}
    settings = {**os.environ, "UV_PYTHON": sys.executable}

    def build():
        subprocess.run(
            [
                sys.executable,
                "scripts/ci/candidate.py",
                "build",
                "candidate",
                "--python",
                sys.executable,
            ],
            cwd=tmp_path,
            env=settings,
            check=True,
        )
        candidate.create(tmp_path / "candidate", commit_sha="a" * 40, git_tree="b" * 40)
        candidate.verify(tmp_path / "candidate", expected_commit="a" * 40)

    if failure == "install":
        project.write_text(
            originals[project].replace("docs = [", 'docs = ["missing-ci-renderer-probe==0",', 1)
        )
        build()
    elif failure == "render":
        config.write_text(
            originals[config].replace(
                "markdown_extensions:", "markdown_extensions:\n  - missing_ci_renderer_extension", 1
            )
        )
    elif failure == "extract":
        readme.write_text(originals[readme].replace("## Quick Start", "## Removed Quick Start", 1))
        quickstart.write_text(
            originals[quickstart].replace("```python\n", "```python\nimport yaml\n", 1)
        )
    else:
        readme.write_text(
            originals[readme].replace(
                "```python\n", "```python\nimport missing_core_quickstart_dependency\n", 1
            )
        )
    command = [
        sys.executable,
        "scripts/ci/test_wheel.py",
        "candidate",
        "--python-version",
        sys.executable,
        "--mode",
        "core",
        "--audit-dir",
        "audit-reports",
    ]
    result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    (tmp_path / "quickstart-failure.stdout").write_text(result.stdout)
    (tmp_path / "quickstart-failure.stderr").write_text(result.stderr)
    assert result.returncode != 0, "a broken quickstart must remain blocking"
    assert marker.is_file(), "quickstart failure suppressed core API contracts"
    assert types_marker.is_file(), "quickstart failure suppressed consumer typing"
    if failure == "extract":
        assert "No module named 'yaml'" in result.stdout + result.stderr, (
            "README extraction failure suppressed the installed core site example"
        )
    for path, contents in originals.items():
        path.write_text(contents)
    if failure == "install":
        build()
    result = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    (tmp_path / "quickstart-corrected.stdout").write_text(result.stdout)
    (tmp_path / "quickstart-corrected.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("job", ["stable-platform", "mps-smoke", "cuda-qualification"])
def test_optional_baseline_is_scanned_after_candidate_preparation_failure(
    candidate_dir, tmp_path, bash_executable, pinned_dependency_audit, job
):
    from scripts.ci import candidate

    _copy_audit_inputs(candidate_dir, tmp_path)
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    (baseline / "pyproject.toml").write_text(
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        f'dependencies=["numpy=={np.__version__}"]\n'
        "[project.optional-dependencies]\nall=[]\n"
    )
    base_sha = _commit_audit_baseline(baseline)
    runtime = tmp_path / "runtime"
    subprocess.run(["uv", "venv", str(runtime), "--python", sys.executable], check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(runtime), f"numpy=={np.__version__}"], check=True
    )
    reports = tmp_path / "audit-reports"
    requirements = reports / "runtime-all-requirements.txt"
    candidate.freeze_requirements(requirements, str(runtime))
    command = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"][job]["steps"]
        if step.get("name")
        in {"Audit installed optional runtime", "Audit installed optional hardware runtime"}
    )
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "RELEASE_VERSION": "",
        "BASE_SHA": base_sha,
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REF": "refs/pull/73/merge",
        "CANDIDATE_AVAILABLE": "true",
        "HARDWARE_ENVIRONMENT": str(tmp_path / "missing-runtime"),
    }
    if job == "stable-platform":
        invalid_identity = subprocess.run(
            [
                sys.executable,
                "scripts/ci/candidate.py",
                "verify",
                "candidate",
                "--expected-commit",
                "f" * 40,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert invalid_identity.returncode != 0
        settings["CANDIDATE_AVAILABLE"] = "false"
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (reports / "candidate-preparation-failure.stdout").write_text(result.stdout)
    (reports / "candidate-preparation-failure.stderr").write_text(result.stderr)
    assert result.returncode == 2, result.stdout + result.stderr
    base = reports / "runtime-all-base.json"
    assert base.is_file(), "candidate preparation failure suppressed the trusted baseline scan"
    assert json.loads(base.read_text())["dependencies"]
    assert (reports / "runtime-all-base.status").read_text().strip() == "0"
    assert (reports / "runtime-all-decision.status").read_text().strip() == "2"
    candidate_report = reports / "runtime-all-candidate.json"
    assert candidate_report.read_text().strip() == "", (
        "failed preparation reused stale candidate inputs"
    )
    candidate.verify(tmp_path / "candidate", expected_commit="a" * 40)
    settings.update({"CANDIDATE_AVAILABLE": "true", "HARDWARE_ENVIRONMENT": str(runtime)})
    result = subprocess.run(
        [bash_executable, "-e", "-c", command],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("setting", ["file", "environment", "worktree"])
def test_candidate_resolver_settings_cannot_change_the_trusted_optional_baseline(
    tmp_path, bash_executable, pinned_dependency_audit, setting
):
    from scripts.ci import candidate

    _copy_audit_inputs(None, tmp_path)
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    (baseline / "pyproject.toml").write_text(
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        'dependencies=["Jinja2>=3.1.5,<3.2"]\n'
        "[project.optional-dependencies]\nall=[]\n"
    )
    base_sha = _commit_audit_baseline(baseline)
    runtime = tmp_path / "runtime"
    subprocess.run(["uv", "venv", str(runtime), "--python", sys.executable], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(runtime), "Jinja2==3.1.5"], check=True)
    requirements = tmp_path / "audit-reports/runtime-all-requirements.txt"
    candidate.freeze_requirements(requirements, str(runtime))
    command = [
        bash_executable,
        "scripts/ci/dependency_audit.sh",
        "--optional",
        "runtime-all",
        str(requirements),
    ]
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "RELEASE_VERSION": "",
        "GITHUB_EVENT_NAME": "pull_request",
        "BASE_SHA": base_sha,
    }
    clean = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert clean.returncode == 1, clean.stdout + clean.stderr
    if setting == "file":
        (tmp_path / "uv.toml").write_text('[pip]\nresolution="lowest-direct"\n')
    elif setting == "environment":
        settings["UV_RESOLUTION"] = "lowest-direct"
    else:
        metadata = baseline / "pyproject.toml"
        metadata.write_text(metadata.read_text().replace("Jinja2>=3.1.5,<3.2", "Jinja2==3.1.5"))
    (tmp_path / "audit-reports/runtime-all-base-requirements.txt").unlink()
    changed = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    (tmp_path / "resolver-setting.stdout").write_text(changed.stdout)
    (tmp_path / "resolver-setting.stderr").write_text(changed.stderr)
    assert changed.returncode == 1, "candidate settings changed the trusted baseline decision"
    report = json.loads((tmp_path / "audit-reports/runtime-all-base.json").read_text())
    jinja = next(item for item in report["dependencies"] if item["name"].lower() == "jinja2")
    assert jinja["version"] != "3.1.5" and not jinja["vulns"]


def test_optional_baseline_dependency_metadata_never_runs_a_source_backend(
    tmp_path, bash_executable, pinned_dependency_audit
):
    from scripts.ci import candidate

    _copy_audit_inputs(None, tmp_path)
    dependency = tmp_path / "source-dependency"
    dependency.mkdir()
    marker = tmp_path / "dependency-backend-executed"
    (dependency / "pyproject.toml").write_text(
        '[build-system]\nrequires=[]\nbuild-backend="record_backend"\nbackend-path=["."]\n'
        '[project]\nname="ci-baseline-source-probe"\nversion="0.0.1"\ndynamic=["dependencies"]\n'
    )
    (dependency / "record_backend.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('metadata backend ran')\n"
        "raise RuntimeError('source dependency backend must not run')\n"
    )
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    project = baseline / "pyproject.toml"
    reference = f"ci-baseline-source-probe @ {dependency.as_uri()}"
    project.write_text(
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        f"dependencies=[{json.dumps(reference)}]\n[project.optional-dependencies]\nall=[]\n"
    )
    runtime = tmp_path / "runtime"
    subprocess.run(["uv", "venv", str(runtime), "--python", sys.executable], check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(runtime), f"numpy=={np.__version__}"], check=True
    )
    requirements = tmp_path / "audit-reports/runtime-all-requirements.txt"
    candidate.freeze_requirements(requirements, str(runtime))
    command = [
        bash_executable,
        "scripts/ci/dependency_audit.sh",
        "--optional",
        "runtime-all",
        str(requirements),
    ]
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "RELEASE_VERSION": "",
        "GITHUB_EVENT_NAME": "pull_request",
        "BASE_SHA": _commit_audit_baseline(baseline),
    }
    rejected = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    (tmp_path / "source-baseline.stdout").write_text(rejected.stdout)
    (tmp_path / "source-baseline.stderr").write_text(rejected.stderr)
    assert rejected.returncode == 2, rejected.stdout + rejected.stderr
    assert not marker.exists(), "trusted baseline dependency resolution executed a source backend"
    assert (
        tmp_path / "audit-reports/runtime-all-base-resolution.status"
    ).read_text().strip() != "0"
    project.write_text(
        project.read_text().replace(json.dumps(reference), json.dumps(f"numpy=={np.__version__}"))
    )
    settings["BASE_SHA"] = _commit_audit_baseline(baseline)
    restored = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert restored.returncode == 0, restored.stdout + restored.stderr


def _resolver_distribution(directory, name, version, dependencies=()):
    source = directory / f"{name}-{version}"
    source.mkdir(parents=True)
    metadata = (
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nProvides-Extra: all\n"
        + "".join(f"Requires-Dist: {value}\n" for value in dependencies)
        + "\n"
    )
    (source / "pyproject.toml").write_text(
        '[build-system]\nrequires=[]\nbuild-backend="backend"\nbackend-path=["."]\n'
        f'[project]\nname="{name}"\nversion="{version}"\n'
    )
    (source / "backend.py").write_text(
        "from pathlib import Path\nfrom zipfile import ZipFile\n"
        f"metadata = {metadata!r}\n"
        f"dist_info = {f'{name}-{version}.dist-info'!r}\n"
        "def prepare_metadata_for_build_wheel(directory, config_settings=None):\n"
        "    target = Path(directory) / dist_info\n"
        "    target.mkdir(exist_ok=True)\n"
        "    (target / 'METADATA').write_text(metadata)\n"
        "    return dist_info\n"
        "def build_wheel(directory, config_settings=None, metadata_directory=None):\n"
        f"    filename = {f'{name}-{version}-py3-none-any.whl'!r}\n"
        "    with ZipFile(Path(directory) / filename, 'w') as wheel:\n"
        "        wheel.writestr(dist_info + '/METADATA', metadata)\n"
        "        wheel.writestr(dist_info + '/WHEEL', "
        "'Wheel-Version: 1.0\\nGenerator: ci-resolver-probe\\nRoot-Is-Purelib: true\\n'"
        " + 'Tag: py3-none-any\\n')\n"
        "        wheel.writestr(dist_info + '/RECORD', '')\n"
        "    return filename\n"
    )
    return source


@pytest.mark.parametrize("warm_cache", [False, True])
def test_optional_candidate_and_baseline_use_the_same_wheel_eligibility(
    tmp_path, bash_executable, pinned_dependency_audit, warm_cache
):
    from scripts.ci import candidate

    _copy_audit_inputs(None, tmp_path)
    index = tmp_path / "index/ci-eligibility-probe"
    index.mkdir(parents=True)
    old = _resolver_distribution(tmp_path, "ci_eligibility_probe", "1.0")
    old_wheel = runpy.run_path(str(old / "backend.py"))["build_wheel"](index)
    new = _resolver_distribution(tmp_path, "ci_eligibility_probe", "2.0")
    source = index / "ci_eligibility_probe-2.0.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        archive.add(new, arcname=new.name)
    (index / "index.html").write_text(
        f'<a href="{old_wheel}">{old_wheel}</a>\n<a href="{source.name}">{source.name}</a>\n'
    )
    index_url = index.parent.as_uri()
    package = _resolver_distribution(tmp_path, "ml4t_models", "0.0.0", ["ci-eligibility-probe>=1"])
    dist = tmp_path / "candidate/dist"
    dist.mkdir(parents=True)
    runpy.run_path(str(package / "backend.py"))["build_wheel"](dist)
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    (baseline / "pyproject.toml").write_text(
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        'dependencies=["ci-eligibility-probe>=1"]\n[project.optional-dependencies]\nall=[]\n'
    )
    script = tmp_path / "scripts/ci/dependency_audit.sh"
    before, resolve, after = script.read_text().partition("resolve_base() (")
    resolve, end, after = after.partition("\nresolve() {")
    script.write_text(
        before
        + "resolve_base() ("
        + resolve.replace("https://pypi.org/simple", index_url)
        + end
        + after
    )
    helper = tmp_path / "scripts/ci/candidate.py"
    helper.write_text(helper.read_text().replace("https://pypi.org/simple", index_url))
    jobs = _workflow("ci.yml")["jobs"]
    install = next(
        step for step in jobs["mps-smoke"]["steps"] if step.get("name") == "Install candidate"
    )
    install["run"] = install["run"].replace(
        "uv pip install", f"uv pip install --default-index {shlex.quote(index_url)}"
    )
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "BASE_SHA": _commit_audit_baseline(baseline),
        "RELEASE_VERSION": "",
        "GITHUB_EVENT_NAME": "pull_request",
        "XDG_CACHE_HOME": str(tmp_path / "shared-cache"),
    }
    settings.pop("UV_CACHE_DIR", None)
    if warm_cache:
        warm = tmp_path / "warm"
        subprocess.run(
            ["uv", "venv", str(warm), "--python", sys.executable], env=settings, check=True
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(warm),
                "--default-index",
                index_url,
                "ci-eligibility-probe==2.0",
            ],
            env=settings,
            check=True,
        )
    _run_workflow_step(
        jobs,
        tmp_path,
        bash_executable,
        settings,
        "mps-smoke",
        "Install candidate",
        0,
        "candidate-wheel-eligibility",
    )
    requirements = tmp_path / "audit-reports/runtime-all-requirements.txt"
    candidate.freeze_requirements(requirements, str(tmp_path / ".mps-venv"), exclude_project=True)
    result = subprocess.run(
        [bash_executable, str(script), "--optional", "runtime-all", str(requirements)],
        cwd=tmp_path,
        env=settings,
        capture_output=True,
        text=True,
    )
    (tmp_path / "baseline-wheel-eligibility.stdout").write_text(result.stdout)
    (tmp_path / "baseline-wheel-eligibility.stderr").write_text(result.stderr)
    base = tmp_path / "audit-reports/runtime-all-base-requirements.txt"
    assert base.exists(), result.stdout + result.stderr
    assert requirements.read_text() == base.read_text(), (
        "candidate and baseline resolve different versions under the same declared requirements: "
        + requirements.read_text()
        + " versus "
        + base.read_text()
    )
    assert "ci-eligibility-probe==1.0" in requirements.read_text()


@pytest.mark.parametrize("cross_page", [False, True])
def test_strict_docs_rejects_a_missing_site_anchor(documentation_job_inputs, cross_page):
    source = documentation_job_inputs / "docs/user-guide/index.md"
    target = (
        documentation_job_inputs / "docs/getting-started/quickstart.md" if cross_page else source
    )
    target.write_text(target.read_text() + "\n## Qualified CI heading\n")
    relative = "../getting-started/quickstart.md" if cross_page else ""
    source.write_text(source.read_text() + f"\n[Local anchor]({relative}#missing-ci-heading)\n")
    settings = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + str(ROOT / "src")}
    command = [sys.executable, "-m", "mkdocs", "build", "--strict"]
    rejected = subprocess.run(
        command, cwd=documentation_job_inputs, env=settings, capture_output=True, text=True
    )
    assert rejected.returncode != 0, "strict site build accepted a missing Markdown anchor"
    assert "missing-ci-heading" in rejected.stdout + rejected.stderr
    source.write_text(source.read_text().replace("#missing-ci-heading", "#qualified-ci-heading"))
    accepted = subprocess.run(
        command, cwd=documentation_job_inputs, env=settings, capture_output=True, text=True
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


@pytest.mark.parametrize(
    "target",
    [
        "anchor",
        "cross-page",
        "route",
        "absolute-route",
        "img-srcset",
        "source-srcset",
        "data-srcset",
        "plain-srcset",
        "preload-srcset",
        "video-poster",
        "object-data",
        "embed-src",
        "svg-use",
        "svg-xlink",
        "svg-fragment",
        "svg-image",
        "svg-image-xlink",
        "svg-feimage",
        "input-image",
    ],
)
def test_prose_ci_rejects_broken_raw_html_links_in_the_generated_site(
    documentation_job_inputs, bash_executable, target
):
    directory = documentation_job_inputs
    source = directory / "docs/user-guide/index.md"
    destination = source if target == "anchor" else directory / "docs/getting-started/quickstart.md"
    destination.write_text(destination.read_text() + "\n## Qualified CI HTML heading\n")
    links = {
        "anchor": ("#missing-ci-html-heading", "#qualified-ci-html-heading"),
        "cross-page": (
            "../getting-started/quickstart/#missing-ci-html-heading",
            "../getting-started/quickstart/#qualified-ci-html-heading",
        ),
        "route": (
            "/docs/models/missing-ci-html-route/",
            "/docs/models/getting-started/quickstart/",
        ),
        "absolute-route": (
            "https://www.ml4trading.io/docs/models/missing-ci-html-route/",
            "https://www.ml4trading.io/docs/models/getting-started/quickstart/",
        ),
    }
    media = "srcset" in target or target in {
        "video-poster",
        "object-data",
        "embed-src",
        "svg-use",
        "svg-xlink",
        "svg-fragment",
        "svg-image",
        "svg-image-xlink",
        "svg-feimage",
        "input-image",
    }
    if media:
        images = directory / "docs/images"
        images.mkdir(exist_ok=True)
        (images / "qualified-ci-responsive.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1">'
            '<symbol id="qualified-icon"></symbol></svg>'
        )
        fallback = "../images/qualified-ci-responsive.svg"
        missing = "../images/missing-ci-responsive.svg"
        media_markup = {
            "img-srcset": f'<img src="{fallback}" srcset="{fallback} 1x, {missing} 2x">',
            "source-srcset": f'<picture><source srcset="{fallback} 400w, {missing} 800w"><img src="{fallback}"></picture>',
            "data-srcset": f'<img src="{fallback}" srcset="data:image/svg+xml,%3Csvg%20xmlns=%22http://www.w3.org/2000/svg%22/%3E 1x, {missing} 2x">',
            "plain-srcset": f'<img src="{fallback}" srcset="{fallback}, {missing}">',
            "preload-srcset": f'<link rel="preload" as="image" href="{fallback}" imagesrcset="{fallback} 1x, {missing} 2x">',
            "video-poster": f'<video src="{fallback}" poster="{missing}"></video>',
            "object-data": f'<object data="{missing}" type="image/svg+xml"></object>',
            "embed-src": f'<embed src="{missing}" type="image/svg+xml">',
            "svg-use": f'<svg><use href="{missing}#qualified-icon"></use></svg>',
            "svg-xlink": f'<svg xmlns:xlink="http://www.w3.org/1999/xlink"><use xlink:href="{missing}#qualified-icon"></use></svg>',
            "svg-fragment": f'<svg><use href="{fallback}#missing-ci-symbol"></use></svg>',
            "svg-image": f'<svg><image href="{missing}"></image></svg>',
            "svg-image-xlink": f'<svg xmlns:xlink="http://www.w3.org/1999/xlink"><image xlink:href="{missing}"></image></svg>',
            "svg-feimage": f'<svg><filter id="image-filter"><feImage href="{missing}"></feImage></filter></svg>',
            "input-image": f'<input type="image" src="{missing}">',
        }[target]
        links[target] = (
            media_markup,
            media_markup.replace(
                "missing-ci-responsive.svg", "qualified-ci-responsive.svg"
            ).replace("missing-ci-symbol", "qualified-icon"),
        )
    broken, corrected = links[target]
    original = source.read_text()
    step = next(
        step["run"]
        for step in _workflow("ci.yml")["jobs"]["docs"]["steps"]
        if step.get("name") == "Check documentation links"
    )
    settings = {
        **os.environ,
        "PYTHONPATH": str(ROOT) + os.pathsep + str(ROOT / "src"),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        "UV_NO_SYNC": "1",
    }
    for link, expected in ((broken, False), (corrected, True)):
        markup = link if media else f'<a href="{link}">Local HTML link</a>'
        source.write_text(original + "\n" + markup + "\n")
        built = subprocess.run(
            [sys.executable, "-m", "mkdocs", "build", "--strict"],
            cwd=directory,
            env=settings,
            capture_output=True,
            text=True,
        )
        assert built.returncode == 0, built.stdout + built.stderr
        result = subprocess.run(
            [bash_executable, "-e", "-c", step],
            cwd=directory,
            env=settings,
            capture_output=True,
            text=True,
        )
        label = "accepted" if expected else "rejected"
        (directory / f"raw-html-{target}-{label}.stdout").write_text(result.stdout)
        (directory / f"raw-html-{target}-{label}.stderr").write_text(result.stderr)
        assert (result.returncode == 0) == expected, (
            "prose CI did not validate reader-visible raw HTML links: "
            + result.stdout
            + result.stderr
        )


@pytest.mark.parametrize("missing", ["file", "anchor"])
def test_docs_job_rejects_missing_nested_rst_link_targets(
    documentation_job_inputs, bash_executable, missing
):
    path = documentation_job_inputs / "docs/getting-started/local-links.rst"
    target = "missing-quickstart.md" if missing == "file" else "#missing-ci-heading"
    corrected = "quickstart.md" if missing == "file" else "#qualified-ci-heading"
    path.write_text(f"Qualified CI heading\n====================\n\n`Local target <{target}>`_\n")
    rejected = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert rejected.returncode != 0, "prose CI accepted a missing nested RST link target"
    assert target in rejected.stdout + rejected.stderr
    path.write_text(path.read_text().replace(target, corrected))
    accepted = _run_documentation_job(documentation_job_inputs, bash_executable, core_only=True)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


@pytest.mark.parametrize("mode", ["core", "integration"])
def test_installed_api_failure_does_not_suppress_consumer_typing(candidate_dir, tmp_path, mode):
    _copy_installed_inputs(candidate_dir, tmp_path)
    marker = tmp_path / "consumer-typing-complete.txt"
    producer = tmp_path / "scripts/ci/test_wheel.py"
    producer.write_text(
        producer.read_text().replace(
            "    _check_consumer_types(test_python, consumer, root)",
            "    _check_consumer_types(test_python, consumer, root)\n"
            f"    if mode == {mode!r}:\n        Path({str(marker)!r}).write_text('complete')",
            1,
        )
    )
    test = (
        tmp_path / "tests" / ("test_types.py" if mode == "core" else "test_integration_surfaces.py")
    )
    original = test.read_text()
    test.write_text(
        original + "\ndef test_installed_api_compatibility_probe():\n"
        "    from ml4t.models import PCAConfig\n"
        "    PCAConfig(unexpected_api_parameter=True)\n"
    )
    command = [
        sys.executable,
        "scripts/ci/test_wheel.py",
        "candidate",
        "--python-version",
        sys.executable,
        "--mode",
        mode,
        "--audit-dir",
        "audit-reports",
    ]
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    (tmp_path / "api-failure.stdout").write_text(failed.stdout)
    (tmp_path / "api-failure.stderr").write_text(failed.stderr)
    assert failed.returncode != 0 and "unexpected_api_parameter" in failed.stdout + failed.stderr
    assert marker.is_file(), "installed API failure suppressed independent consumer typing"
    test.write_text(original)
    passed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert passed.returncode == 0, passed.stdout + passed.stderr


def test_trusted_contributor_baseline_does_not_join_candidate_workspace(
    tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_audit_inputs(None, tmp_path)
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    metadata = (
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        'dependencies=["packaging==25.0"]\n'
        "[project.optional-dependencies]\ndocs=[]\n"
        "[dependency-groups]\ndev=[]\n"
    )
    (baseline / "pyproject.toml").write_text(metadata)
    subprocess.run(
        ["uv", "--no-config", "lock", "--project", str(baseline), "--python", sys.executable],
        check=True,
    )
    base_sha = _commit_audit_baseline(baseline)
    project = tmp_path / "pyproject.toml"
    project.write_text(metadata + '\n[tool.uv.workspace]\nmembers=[".audit-base", "tmp.*"]\n')
    runner = tmp_path.parent / (tmp_path.name + "-runner")
    runner.mkdir()
    settings = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "BASE_SHA": base_sha,
        "GITHUB_EVENT_NAME": "pull_request",
        "RUNNER_TEMP": str(runner),
        "TMPDIR": str(tmp_path),
        "RELEASE_VERSION": "",
    }
    command = [bash_executable, "scripts/ci/dependency_audit.sh"]
    failed = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    (tmp_path / "workspace-baseline.stdout").write_text(failed.stdout)
    (tmp_path / "workspace-baseline.stderr").write_text(failed.stderr)
    assert failed.returncode == 2, "a failed candidate workspace must remain blocking"
    reports = tmp_path / "audit-reports"
    assert (reports / "base.status").read_text().strip() == "0", (
        "candidate workspace captured the independently available trusted baseline"
    )
    assert (reports / "base-validation.status").read_text().strip() == "0"
    project.write_text(metadata)
    subprocess.run(
        ["uv", "--no-config", "lock", "--project", str(tmp_path), "--python", sys.executable],
        check=True,
    )
    passed = subprocess.run(command, cwd=tmp_path, env=settings, capture_output=True, text=True)
    assert passed.returncode == 0, passed.stdout + passed.stderr


def test_trusted_contributor_lock_export_never_executes_the_baseline_backend(
    tmp_path, bash_executable, pinned_dependency_audit
):
    _copy_audit_inputs(None, tmp_path)
    policy = tmp_path / ".audit-policy/scripts"
    policy.mkdir(parents=True)
    shutil.copy2(pinned_dependency_audit, policy / "dependency_audit.py")
    metadata = (
        '[project]\nname="ml4t-models"\nversion="0.0.0"\n'
        'dependencies=["packaging==25.0"]\n'
        "[project.optional-dependencies]\ndocs=[]\n"
        "[dependency-groups]\ndev=[]\n"
    )
    (tmp_path / "pyproject.toml").write_text(metadata)
    subprocess.run(
        ["uv", "--no-config", "lock", "--project", str(tmp_path), "--python", sys.executable],
        check=True,
    )
    baseline = tmp_path / ".audit-base"
    baseline.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(tmp_path / name, baseline / name)
    project = baseline / "pyproject.toml"
    project.write_text(
        metadata.replace('version="0.0.0"', 'dynamic=["version"]')
        + '\n[build-system]\nrequires=[]\nbuild-backend="poisoned_backend"\nbackend-path=["."]\n'
    )
    marker = tmp_path / "baseline-backend-executed"
    (baseline / "poisoned_backend.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed')\n"
        "raise RuntimeError('baseline export executed a build backend')\n"
    )
    _commit_audit_baseline(baseline)
    subprocess.run(["git", "-C", str(baseline), "add", "poisoned_backend.py"], check=True)
    base_sha = _commit_audit_baseline(baseline)
    result = subprocess.run(
        [bash_executable, "scripts/ci/dependency_audit.sh"],
        cwd=tmp_path,
        env={
            **os.environ,
            "UV_PYTHON": sys.executable,
            "BASE_SHA": base_sha,
            "GITHUB_EVENT_NAME": "pull_request",
            "RELEASE_VERSION": "",
        },
        capture_output=True,
        text=True,
    )
    (tmp_path / "baseline-backend.stdout").write_text(result.stdout)
    (tmp_path / "baseline-backend.stderr").write_text(result.stderr)
    assert not marker.exists(), "exporting a trusted lock executed its build backend"
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "audit-reports/base-validation.status").read_text().strip() == "0"


@pytest.mark.parametrize("location", ["checkout", "pythonpath"])
@pytest.mark.parametrize("module", ["pip_audit", "json"])
def test_trusted_audit_python_does_not_import_candidate_modules(
    tmp_path, bash_executable, pinned_dependency_audit, location, module
):
    _copy_audit_inputs(None, tmp_path)
    shadow = tmp_path if location == "checkout" else tmp_path / "candidate-modules"
    shadow.mkdir(exist_ok=True)
    marker = tmp_path / "candidate-module-imported"
    (shadow / f"{module}.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('imported')\n"
        "raise RuntimeError('candidate module imported by trusted audit')\n"
    )
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging==25.0\n")
    environment = {
        **os.environ,
        "UV_PYTHON": sys.executable,
        "ML4T_DEPENDENCY_AUDIT_SCRIPT": str(pinned_dependency_audit.resolve()),
    }
    if location == "pythonpath":
        environment["PYTHONPATH"] = str(shadow)
    result = subprocess.run(
        [
            bash_executable,
            "scripts/ci/dependency_audit.sh",
            "--strict",
            "runtime",
            str(requirements),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    (tmp_path / "candidate-import.stdout").write_text(result.stdout)
    (tmp_path / "candidate-import.stderr").write_text(result.stderr)
    assert not marker.exists(), "trusted audit imported a candidate-controlled Python module"
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "audit-reports/runtime-validation.status").read_text().strip() == "0"


def test_strict_docs_rejects_an_unresolved_extensionless_route(documentation_job_inputs):
    page = documentation_job_inputs / "docs/user-guide/index.md"
    page.write_text(page.read_text() + "\n[Quickstart](../getting-started/missing-quickstart/)\n")
    command = [sys.executable, "-m", "mkdocs", "build", "--strict"]
    environment = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + str(ROOT / "src")}
    rejected = subprocess.run(
        command, cwd=documentation_job_inputs, env=environment, capture_output=True, text=True
    )
    assert rejected.returncode != 0, "strict prose build accepted an unresolved extensionless route"
    assert "missing-quickstart/" in rejected.stdout + rejected.stderr
    page.write_text(page.read_text().replace("missing-quickstart/", "quickstart.md"))
    accepted = subprocess.run(
        command, cwd=documentation_job_inputs, env=environment, capture_output=True, text=True
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
