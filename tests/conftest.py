from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def candidate_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from scripts.ci import candidate

    root = Path(__file__).parents[1]
    directory = tmp_path_factory.mktemp("candidate")
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/ci/candidate.py"),
            "build",
            str(directory),
            "--python",
            sys.executable,
        ],
        cwd=root,
        check=True,
    )
    candidate.create(directory, commit_sha="a" * 40, git_tree="b" * 40)
    return directory
