"""Execute the first README quick-start example against an installed distribution."""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path


def extract_python_blocks(markdown: str) -> list[str]:
    blocks = []
    fence = ""
    python = False
    lines: list[str] = []
    for line in markdown.splitlines(keepends=True):
        stripped = line.strip()
        if fence:
            if len(stripped) >= len(fence) and set(stripped) == {fence[0]}:
                if python:
                    blocks.append(textwrap.dedent("".join(lines)))
                fence = ""
                lines = []
            else:
                lines.append(line)
        elif opening := re.fullmatch(r"[ \t]*(`{3,}|~{3,})([^\r\n]*)", line.rstrip("\r\n")):
            fence, info = opening.groups()
            info = info.strip()
            python = bool(re.match(r"(?:python|py)(?:\s|$)", info)) or (
                info.startswith("{")
                and info.endswith("}")
                and bool(re.search(r"(?:^|\s)\.(?:python|py)(?:\s|$)", info[1:-1]))
            )
    return blocks


def extract_quick_start(markdown: str) -> str:
    _, marker, remainder = markdown.partition("## Quick Start")
    if not marker:
        raise ValueError("README has no Quick Start section")
    section = remainder.partition("\n## ")[0]
    blocks = extract_python_blocks(section)
    if not blocks:
        raise ValueError("README Quick Start has no Python example")
    return "\n\n".join(blocks)


def run(readme: Path, expected_version: str) -> None:
    import numpy as np

    import ml4t.models as models

    if models.__version__ != expected_version:
        raise RuntimeError(
            f"installed version {models.__version__!r} does not match {expected_version!r}"
        )
    np.random.seed(0)
    source = extract_quick_start(readme.read_text(encoding="utf-8"))
    exec(compile(source, "README.md", "exec"), {"__name__": "__main__"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--readme", type=Path, default=Path(__file__).parents[2] / "README.md")
    args = parser.parse_args()
    run(args.readme, args.expected_version)


if __name__ == "__main__":
    main()
