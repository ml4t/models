"""Execute README quick-start examples against an installed distribution."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path

import markdown


class _PythonBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self.tags: list[tuple[str, bool]] = []
        self.source: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = (dict(attrs).get("class") or "").casefold().split()
        python = bool(self.tags and self.tags[-1][1]) or bool(
            set(classes)
            & {f"language-{name}" for name in ("python", "python3", "py", "py3", "pyi")}
        )
        self.tags.append((tag, python))
        if tag == "code" and python and any(name == "pre" for name, _ in self.tags):
            self.source = []

    def handle_data(self, data: str) -> None:
        if self.source is not None:
            self.source.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self.source is not None:
            self.blocks.append("".join(self.source))
            self.source = None
        while self.tags:
            if self.tags.pop()[0] == tag:
                break


def extract_python_blocks(source: str) -> list[str]:
    rendered = markdown.markdown(
        source,
        extensions=["attr_list", "pymdownx.highlight", "pymdownx.superfences"],
        extension_configs={"pymdownx.highlight": {"pygments_lang_class": True}},
    )
    parser = _PythonBlocks()
    parser.feed(rendered)
    return parser.blocks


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
