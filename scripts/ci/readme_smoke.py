"""Execute README quick-start examples against an installed distribution."""

from __future__ import annotations

import argparse
import json
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig

CONFIG = Path(__file__).resolve().parents[2] / "mkdocs.yml"


@cache
def _configuration(config_file: Path) -> MkDocsConfig:
    from mkdocs.config import load_config

    config = load_config(config_file=str(config_file))
    snippets = config.mdx_configs.get("pymdownx.snippets", {})
    if "base_path" in snippets:
        snippets["base_path"] = [str(config_file.parent / path) for path in snippets["base_path"]]
    return config


class _PythonBlocks(HTMLParser):
    def __init__(self, section: str | None = None) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self.tags: list[tuple[str, bool]] = []
        self.source: list[str] | None = None
        self.section = section
        self.active = section is None
        self.found_section = False
        self.heading: list[str] | None = None
        self.permalink = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = (dict(attrs).get("class") or "").casefold().split()
        if tag == "h2" and self.section is not None:
            self.heading = []
            self.active = False
        if tag == "a":
            self.permalink = "headerlink" in classes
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
        if self.heading is not None and not self.permalink:
            self.heading.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self.source is not None:
            if self.active:
                self.blocks.append("".join(self.source))
            self.source = None
        if tag == "h2" and self.heading is not None:
            self.active = " ".join("".join(self.heading).split()) == self.section
            self.found_section |= self.active
            self.heading = None
        if tag == "a":
            self.permalink = False
        while self.tags:
            if self.tags.pop()[0] == tag:
                break


def _blocks(source: str, config_file: Path, section: str | None = None) -> _PythonBlocks:
    import markdown

    config = _configuration(config_file.resolve())
    rendered = markdown.markdown(
        source,
        extensions=config.markdown_extensions,
        extension_configs=config.mdx_configs,
    )
    parser = _PythonBlocks(section)
    parser.feed(rendered)
    return parser


def extract_python_blocks(source: str, *, config_file: Path = CONFIG) -> list[str]:
    return _blocks(source, config_file).blocks


def execute_document(
    path: Path, namespace: dict[str, object], *, config_file: Path = CONFIG
) -> None:
    source = path.read_text(encoding="utf-8")
    if path.suffix != ".rst":
        for block in extract_python_blocks(source, config_file=config_file):
            exec(compile(block, str(path), "exec", dont_inherit=True), namespace)
        return
    import doctest

    from docutils import nodes
    from docutils.core import publish_doctree

    tree = publish_doctree(
        source,
        source_path=str(path),
        settings_overrides={
            "file_insertion_enabled": False,
            "raw_enabled": False,
            "halt_level": 2,
        },
    )
    for node in tree.findall(
        lambda item: isinstance(item, (nodes.literal_block, nodes.doctest_block))
    ):
        if isinstance(node, nodes.doctest_block):
            test = doctest.DocTestParser().get_doctest(
                node.rawsource, namespace, str(path), str(path), (node.line or 1) - 1
            )
            test.globs = namespace
            doctest.DebugRunner(verbose=False).run(test, clear_globs=False)
        elif {"python", "python3", "py", "py3", "pyi"}.intersection(
            label.casefold() for label in node["classes"]
        ):
            exec(compile(node.rawsource, str(path), "exec", dont_inherit=True), namespace)


def extract_quick_start(source: str, *, config_file: Path = CONFIG) -> list[str]:
    parser = _blocks(source, config_file, section="Quick Start")
    if not parser.found_section:
        raise ValueError("README has no Quick Start section")
    if not parser.blocks:
        raise ValueError("README Quick Start has no Python example")
    return parser.blocks


def execute(blocks: list[str], expected_version: str, *, filename: str = "README.md") -> None:
    import numpy as np

    import ml4t.models as models

    if models.__version__ != expected_version:
        raise RuntimeError(
            f"installed version {models.__version__!r} does not match {expected_version!r}"
        )
    np.random.seed(0)
    namespace = {"__name__": "__main__"}
    for source in blocks:
        exec(compile(source, filename, "exec", dont_inherit=True), namespace)


def run(readme: Path, expected_version: str) -> None:
    blocks = extract_quick_start(
        readme.read_text(encoding="utf-8"), config_file=readme.parent / "mkdocs.yml"
    )
    execute(blocks, expected_version, filename=str(readme))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-version")
    parser.add_argument("--readme", type=Path, default=Path(__file__).parents[2] / "README.md")
    parser.add_argument("--quickstart", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-blocks", type=Path)
    mode.add_argument("--blocks", type=Path)
    args = parser.parse_args()
    if args.write_blocks:
        from importlib.metadata import version

        blocks = extract_quick_start(
            args.readme.read_text(encoding="utf-8"), config_file=args.readme.parent / "mkdocs.yml"
        )
        quickstart = args.quickstart or args.readme.parent / "docs/getting-started/quickstart.md"
        site_blocks = extract_python_blocks(
            quickstart.read_text(encoding="utf-8"), config_file=args.readme.parent / "mkdocs.yml"
        )
        if not site_blocks:
            raise ValueError("Site Quickstart has no Python example")
        args.write_blocks.write_text(
            json.dumps(
                {
                    "version": version("ml4t-models"),
                    "examples": [
                        {"path": str(args.readme), "blocks": blocks},
                        {"path": str(quickstart), "blocks": site_blocks},
                    ],
                }
            ),
            encoding="utf-8",
        )
    elif args.blocks:
        payload = json.loads(args.blocks.read_text(encoding="utf-8"))
        for example in payload["examples"]:
            execute(
                example["blocks"],
                args.expected_version or payload["version"],
                filename=example["path"],
            )
    else:
        if args.expected_version is None:
            parser.error("--expected-version is required when executing the README directly")
        run(args.readme, args.expected_version)


if __name__ == "__main__":
    main()
