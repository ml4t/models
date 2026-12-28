from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import ml4t.models as models


def test_public_repo_has_no_tracked_internal_or_generated_artifacts() -> None:
    assert models.__version__
    root = Path(__file__).parents[1]
    output = subprocess.check_output(
        ["git", "ls-files"],
        cwd=root,
        text=True,
    )
    tracked_files = output.splitlines()
    forbidden_fragments = (
        "/archive/",
        "/_archive/",
        ".agents/",
        ".workspace/",
        "__pycache__/",
        ".coverage",
        ".pytest_cache/",
        ".ruff_cache/",
        "dist/",
        "site/",
    )

    offenders = [
        path
        for path in tracked_files
        if any(fragment in f"/{path}" for fragment in forbidden_fragments)
    ]

    assert offenders == []


def test_readme_ecosystem_image_is_tracked() -> None:
    root = Path(__file__).parents[1]
    assert (root / "docs/images/ml4t_ecosystem_workflow_color.png").is_file()


def test_workflow_actions_are_pinned_to_commits() -> None:
    root = Path(__file__).parents[1]
    workflows = tuple((root / ".github/workflows").glob("*.yml"))
    action_references = [
        line.strip()
        for workflow in workflows
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if "uses:" in line and "uses: ./" not in line
    ]

    assert action_references
    assert all(re.search(r"@[0-9a-f]{40}(?:\s|$)", line) for line in action_references)


def test_git_text_files_have_platform_independent_line_endings() -> None:
    root = Path(__file__).parents[1]

    assert "* text=auto eol=lf" in (root / ".gitattributes").read_text(encoding="utf-8")


def test_python_315_qualifies_the_published_core_without_torch() -> None:
    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    workflows = tuple(
        (root / ".github/workflows" / name).read_text(encoding="utf-8")
        for name in ("ecosystem.yml", "release.yml")
    )

    assert not any(
        "torch" in requirement and "python_version >= '3.15'" in requirement
        for requirement in project["dependency-groups"]["test"]
    )
    assert not any(
        "torch" in requirement and "python_version >= '3.15'" in requirement
        for requirement in project["project"]["optional-dependencies"]["deep"]
    )
    assert "pytorch-nightly" not in (root / "pyproject.toml").read_text(encoding="utf-8")
    expected = {
        "tests/test_configs.py",
        "tests/test_forecasters.py",
        "tests/test_integration_data.py",
        "tests/test_pca_pipeline.py",
        "tests/test_rp_pca.py",
        "tests/test_types.py",
    }
    configured_paths = []
    for workflow in workflows:
        match = re.search(
            r"(?m)^      prerelease-test-paths: >-\n(?P<paths>(?:        .*\n?)+)",
            workflow,
        )
        assert match is not None
        configured_paths.append(set(re.findall(r'"([^"]+)"', match["paths"])))

    assert configured_paths == [expected, expected]


def test_release_promotes_qualified_candidate_without_rebuilding() -> None:
    root = Path(__file__).parents[1]
    workflow = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    verifier = (root / "scripts/ci/verify_docs_deployment.py").read_text(encoding="utf-8")

    assert "uv build" not in workflow
    assert "uses: ./.github/workflows/ci.yml" in workflow
    assert '--expected-tag "v${{ needs.validate.outputs.version }}"' in workflow
    assert "packages-dir: candidate/dist/" in workflow
    assert "name: Publish Qualified Documentation" in workflow
    assert 'run: test -n "$DOCS_DEPLOY_KEY"' in workflow
    assert "scripts/ci/verify_docs_deployment.py" in workflow
    assert "https://www.ml4trading.io/docs/models/release.json" in verifier
    assert "needs: [validate, ecosystem-qualification, select-candidate, docs]" in workflow
    assert '--repo "${{ github.repository }}"' in workflow


def test_security_policy_has_a_private_reporting_route_and_supported_versions() -> None:
    root = Path(__file__).parents[1]
    policy = (root / "SECURITY.md").read_text(encoding="utf-8")

    assert "pm@ml4trading.io" in policy
    assert "Do not open a public issue" in policy
    assert "Latest stable `0.1.x`" in policy
