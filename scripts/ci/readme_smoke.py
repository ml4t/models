"""Execute README quick-start examples against an installed distribution."""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path


def _unquote(line: str, depth: int) -> str:
    for _ in range(depth):
        line = re.sub(r"^[ \t]*>[ \t]?", "", line, count=1)
    return line


def extract_python_blocks(markdown: str) -> list[str]:
    blocks = []
    fence = ""
    python = False
    lines: list[str] = []
    quote_depth = 0
    for line in markdown.splitlines(keepends=True):
        if fence:
            line = _unquote(line, quote_depth)
            stripped = line.strip()
            if len(stripped) >= len(fence) and set(stripped) == {fence[0]}:
                if python:
                    blocks.append(textwrap.dedent("".join(lines)))
                fence = ""
                lines = []
            else:
                lines.append(line)
            continue
        quote_depth = 0
        while prefix := re.match(r"[ \t]*>[ \t]?", line):
            quote_depth += 1
            line = line[prefix.end() :]
        if opening := re.fullmatch(r"[ \t]*(`{3,}|~{3,})([^\r\n]*)", line.rstrip("\r\n")):
            fence, info = opening.groups()
            info = info.strip().casefold()
            if info.startswith("{") and info.endswith("}"):
                info = info[1:-1].strip()
                python = bool(re.search(r"(?:^|\s)\.?\b(?:python3?|py(?:3|i)?)(?:\s|$)", info))
            else:
                python = bool(re.match(r"\.?(?:python3?|py(?:3|i)?)(?:\s|$)", info))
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
