from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from scripts.ci.readme_smoke import execute_blocks, execute_isolated, extract_python_blocks

EXAMPLES = (
    "latent_factor_pipeline.py",
    "latent_factor_variants.py",
    "stochastic_discount_factor.py",
    "direct_asset_prediction.py",
    "portfolio_learning.py",
    "portfolio_neural.py",
    "integration_handoff.py",
)


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_execute(example: str) -> None:
    runpy.run_path(str(Path(__file__).parents[1] / "examples" / example))


def test_documented_quickstart_executes(capfd: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).parents[1]
    content = (root / "docs/getting-started/quickstart.md").read_text(encoding="utf-8")
    sources = extract_python_blocks(content, config_file=root / "mkdocs.yml")
    assert sources, "Quickstart must contain an executable Python example"
    namespace = {"__name__": "__main__"}
    execute_isolated(execute_blocks, sources, namespace, filename="quickstart.md")
    assert capfd.readouterr().out == "forecast shape: (2, 6)\n"
