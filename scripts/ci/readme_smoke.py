"""Execute README quick-start examples against an installed distribution."""

from __future__ import annotations

import argparse
import json
from contextlib import suppress
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urljoin, urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable

    from mkdocs.config.defaults import MkDocsConfig

CONFIG = Path(__file__).resolve().parents[2] / "mkdocs.yml"
PYTHON_LANGUAGES = frozenset({"python", "python3", "py", "py3", "pyi"})
CONSOLE_LANGUAGES = frozenset({"pycon", "python-console"})


@cache
def _configuration(config_file: Path) -> MkDocsConfig:
    from mkdocs.config import load_config

    config = load_config(config_file=str(config_file))
    snippets = config.mdx_configs.get("pymdownx.snippets", {})
    if "base_path" in snippets:
        snippets["base_path"] = [str(config_file.parent / path) for path in snippets["base_path"]]
    return config


def _srcset_urls(value: str) -> list[str]:
    whitespace = " \t\n\r\f"
    urls = []
    position = 0
    while position < len(value):
        while position < len(value) and value[position] in whitespace + ",":
            position += 1
        start = position
        while position < len(value) and value[position] not in whitespace:
            position += 1
        url = value[start:position]
        if not url:
            break
        urls.append(url.rstrip(","))
        if url.endswith(","):
            continue
        in_parentheses = False
        while position < len(value):
            character = value[position]
            position += 1
            if character == "(":
                in_parentheses = True
            elif character == ")":
                in_parentheses = False
            elif character == "," and not in_parentheses:
                break
    return urls


class _PythonBlocks(HTMLParser):
    def __init__(self, section: str | None = None) -> None:
        super().__init__()
        self.blocks: list[tuple[str, bool]] = []
        self.tags: list[tuple[str, str | None]] = []
        self.source: list[str] | None = None
        self.source_console = False
        self.section = section
        self.active = section is None
        self.found_section = False
        self.heading: list[str] | None = None
        self.permalink = False
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if identifier := values.get("id"):
            self.ids.add(identifier)
        if tag == "a" and (identifier := values.get("name")):
            self.ids.add(identifier)
        attribute = (
            "href"
            if tag in {"a", "area", "link", "use", "image", "feimage"}
            else "src"
            if tag in {"img", "script", "iframe", "source", "audio", "video", "track", "embed"}
            or (tag == "input" and (values.get("type") or "").casefold() == "image")
            else "data"
            if tag == "object"
            else ""
        )
        if link := values.get(attribute):
            self.links.append(link)
        if tag in {"a", "use", "image", "feimage"} and (link := values.get("xlink:href")):
            self.links.append(link)
        if tag == "video" and (poster := values.get("poster")):
            self.links.append(poster)
        responsive = (
            "srcset" if tag in {"img", "source"} else "imagesrcset" if tag == "link" else ""
        )
        if candidates := values.get(responsive):
            self.links.extend(_srcset_urls(candidates))
        classes = (values.get("class") or "").casefold().split()
        if tag == "h2" and self.section is not None:
            self.heading = []
            self.active = False
        if tag == "a":
            self.permalink = "headerlink" in classes
        language = self.tags[-1][1] if self.tags else None
        if set(classes) & {f"language-{name}" for name in CONSOLE_LANGUAGES}:
            language = "console"
        elif set(classes) & {f"language-{name}" for name in PYTHON_LANGUAGES}:
            language = "python"
        self.tags.append((tag, language))
        if tag == "code" and language and any(name == "pre" for name, _ in self.tags):
            self.source = []
            self.source_console = language == "console"

    def handle_data(self, data: str) -> None:
        if self.source is not None:
            self.source.append(data)
        if self.heading is not None and not self.permalink:
            self.heading.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self.source is not None:
            if self.active:
                self.blocks.append(("".join(self.source), self.source_console))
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


def extract_python_blocks(source: str, *, config_file: Path = CONFIG) -> list[tuple[str, bool]]:
    return _blocks(source, config_file).blocks


def _rst_tree(path: Path):
    from docutils.core import publish_doctree

    return publish_doctree(
        path.read_text(encoding="utf-8"),
        source_path=str(path),
        settings_overrides={
            "file_insertion_enabled": False,
            "raw_enabled": False,
            "halt_level": 2,
        },
    )


def _document_links(path: Path, config_file: Path) -> tuple[list[str], set[str]]:
    if path.suffix.lower() == ".svg":
        from xml.etree import ElementTree

        return [], {
            identifier for node in ElementTree.parse(path).iter() if (identifier := node.get("id"))
        }
    if path.suffix == ".rst":
        from docutils import nodes

        links = []
        identifiers = set()
        for node in _rst_tree(path).findall(nodes.Element):
            identifiers.update(node.get("ids", []))
            if isinstance(node, nodes.reference):
                if link := node.get("refuri"):
                    links.append(link)
                elif identifier := node.get("refid"):
                    links.append("#" + identifier)
            elif isinstance(node, nodes.image):
                links.append(node["uri"])
        return links, identifiers
    if path.suffix.lower() == ".html":
        parser = _PythonBlocks()
        parser.feed(path.read_text(encoding="utf-8"))
    else:
        parser = _blocks(path.read_text(encoding="utf-8"), config_file)
    return parser.links, parser.ids


def check_documentation_links(root: Path, *, site: Path | None = None) -> None:
    root = root.resolve()
    documents = [
        root / name
        for name in ("README.md", "README.rst", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md")
        if (root / name).is_file()
    ]
    documents.extend(sorted((root / "docs").rglob("*.rst")))
    if not documents:
        raise ValueError(f"No root documentation in {root}")
    config = root / "mkdocs.yml"
    site_url = ""
    if site is not None:
        site = site.resolve()
        settings = _configuration(config.resolve())
        if not settings.site_url:
            raise ValueError("site_url is required to validate generated documentation links")
        site_url = settings.site_url.rstrip("/") + "/"
        excluded = None
        if settings.theme.custom_dir and Path(settings.theme.custom_dir).is_relative_to(
            settings.docs_dir
        ):
            excluded = site / Path(settings.theme.custom_dir).relative_to(settings.docs_dir)
        pages = sorted(
            page
            for page in site.rglob("*.html")
            if excluded is None or not page.is_relative_to(excluded)
        )
        if not pages:
            raise ValueError(f"No generated HTML pages in {site}")
        documents.extend(pages)
    origin = urlsplit(site_url)
    prefix = unquote(origin.path)
    rendered = {path: _document_links(path, config) for path in documents}
    references = 0
    for path in documents:
        generated = site is not None and path.is_relative_to(site)
        boundary = root
        page_url = ""
        suffixes = {".md", ".rst", ".html", ".svg"}
        if generated:
            assert site is not None
            boundary = site
            relative = path.relative_to(site).as_posix()
            if path.name == "index.html":
                relative = relative.removesuffix("index.html")
            page_url = urljoin(site_url, relative)
            suffixes = {".html", ".svg"}
        for link in rendered[path][0]:
            if generated:
                assert site is not None
                url = urlsplit(urljoin(page_url, link))
                url_path = unquote(url.path)
                if (
                    url.scheme not in {"http", "https"}
                    or url.netloc.casefold() != origin.netloc.casefold()
                    or not url_path.startswith(prefix)
                ):
                    continue
                target = (site / url_path.removeprefix(prefix)).resolve()
                if url_path.endswith("/") or target.is_dir():
                    target = (target / "index.html").resolve()
            else:
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path
            references += 1
            if not target.is_relative_to(boundary) or not target.exists():
                raise ValueError(f"{path.relative_to(boundary)}: local link has no target: {link}")
            if url.fragment and target.suffix.lower() in suffixes:
                if target not in rendered:
                    rendered[target] = _document_links(target, config)
                if unquote(url.fragment) not in rendered[target][1]:
                    raise ValueError(
                        f"{path.relative_to(boundary)}: local link has no anchor: {link}"
                    )
    print(f"Parsed {len(rendered)} documentation files; validated {references} local links")


def execute_blocks(
    blocks: list[tuple[str, bool]], namespace: dict[str, object], *, filename: str
) -> None:
    import builtins
    import codeop
    import doctest

    missing = object()
    previous = vars(builtins).pop("_", missing)
    try:
        compiler = codeop.Compile()
        compiler.flags = 0
        for source, console in blocks:
            if console:
                test = doctest.DocTestParser().get_doctest(source, namespace, filename, filename, 0)
                if not any(
                    not example.options.get(doctest.SKIP, False) for example in test.examples
                ):
                    raise ValueError(f"Console block in {filename} has no runnable examples")
                runner = doctest.DocTestRunner(verbose=False, optionflags=doctest.FAIL_FAST)
                for example in test.examples:
                    if not example.options.get(doctest.SKIP, False):
                        with suppress(SyntaxError, OverflowError, ValueError):
                            compiler(example.source, filename, "single")
                    single = doctest.DocTest([example], namespace, filename, filename, 0, None)
                    single.globs = namespace
                    result = runner.run(single, compileflags=compiler.flags, clear_globs=False)
                    if result.failed:
                        raise RuntimeError(f"doctest failed in {filename}")
            else:
                exec(compile(source, filename, "exec", dont_inherit=True), namespace)
    finally:
        if previous is missing:
            vars(builtins).pop("_", None)
        else:
            vars(builtins)["_"] = previous


def execute_document(
    path: Path, namespace: dict[str, object], *, config_file: Path = CONFIG
) -> None:
    if path.suffix != ".rst":
        execute_blocks(
            extract_python_blocks(path.read_text(encoding="utf-8"), config_file=config_file),
            namespace,
            filename=str(path),
        )
        return
    from docutils import nodes

    tree = _rst_tree(path)
    blocks = []
    for node in tree.findall(
        lambda item: isinstance(item, (nodes.literal_block, nodes.doctest_block))
    ):
        if isinstance(node, nodes.doctest_block):
            blocks.append((node.rawsource, True))
        else:
            languages = {label.casefold() for label in node["classes"]}
            if (PYTHON_LANGUAGES | CONSOLE_LANGUAGES) & languages:
                blocks.append((node.rawsource, bool(CONSOLE_LANGUAGES & languages)))
    execute_blocks(blocks, namespace, filename=str(path))


def _execute_in_directory(function, args, kwargs, directory, completed):
    import os

    os.chdir(directory)
    function(*args, **kwargs)
    completed.set()


def execute_isolated(function: Callable[..., None], *args: object, **kwargs: object) -> None:
    import multiprocessing
    import tempfile

    with tempfile.TemporaryDirectory(prefix="document-") as directory:
        context = multiprocessing.get_context("spawn")
        completed = context.Event()
        process = context.Process(
            target=_execute_in_directory, args=(function, args, kwargs, directory, completed)
        )
        process.start()
        process.join()
        if process.exitcode != 0 or not completed.is_set():
            raise RuntimeError("document failed in an isolated process")


def extract_quick_start(source: str, *, config_file: Path = CONFIG) -> list[tuple[str, bool]]:
    parser = _blocks(source, config_file, section="Quick Start")
    if not parser.found_section:
        raise ValueError("README has no Quick Start section")
    if not parser.blocks:
        raise ValueError("README Quick Start has no Python example")
    return parser.blocks


def execute(
    blocks: list[tuple[str, bool]], expected_version: str, *, filename: str = "README.md"
) -> None:
    import numpy as np

    import ml4t.models as models

    if models.__version__ != expected_version:
        raise RuntimeError(
            f"installed version {models.__version__!r} does not match {expected_version!r}"
        )
    np.random.seed(0)
    namespace: dict[str, object] = {"__name__": "__main__"}
    execute_blocks(blocks, namespace, filename=filename)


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
    parser.add_argument("--site", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-links", action="store_true")
    mode.add_argument("--write-blocks", type=Path)
    mode.add_argument("--blocks", type=Path)
    args = parser.parse_args()
    if args.check_links:
        check_documentation_links(args.readme.parent, site=args.site)
    elif args.write_blocks:
        from importlib.metadata import version

        args.write_blocks.unlink(missing_ok=True)
        quickstart = args.quickstart or args.readme.parent / "docs/getting-started/quickstart.md"
        examples = []
        failures = []
        for path, extract in (
            (args.readme, extract_quick_start),
            (quickstart, extract_python_blocks),
        ):
            try:
                blocks = extract(
                    path.read_text(encoding="utf-8"), config_file=args.readme.parent / "mkdocs.yml"
                )
                if not blocks:
                    raise ValueError("Quickstart has no Python example")
                examples.append({"path": str(path), "blocks": blocks})
            except Exception as error:
                failures.append(f"{path}: {type(error).__name__}: {error}")
        args.write_blocks.write_text(
            json.dumps(
                {
                    "version": version("ml4t-models"),
                    "examples": examples,
                    "errors": failures,
                }
            ),
            encoding="utf-8",
        )
        if failures:
            raise ExceptionGroup("Quickstart extraction failed", [ValueError(x) for x in failures])
    elif args.blocks:
        payload = json.loads(args.blocks.read_text(encoding="utf-8"))
        failures: list[Exception] = [ValueError(error) for error in payload.get("errors", [])]
        for example in payload["examples"]:
            try:
                execute_isolated(
                    execute,
                    example["blocks"],
                    args.expected_version or payload["version"],
                    filename=example["path"],
                )
            except RuntimeError as error:
                failures.append(RuntimeError(f"{example['path']}: {error}"))
        if failures:
            raise ExceptionGroup("Quickstart examples failed", failures)
    else:
        if args.expected_version is None:
            parser.error("--expected-version is required when executing the README directly")
        run(args.readme, args.expected_version)


if __name__ == "__main__":
    main()
