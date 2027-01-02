# ml4t-models

Finance-specific models for latent-factor estimation, factor-premium forecasting, stochastic
discount factors, direct asset prediction, and end-to-end portfolio learning. The package separates
model estimation from forecasting and mapping so outputs can move explicitly into ML4T Backtest and
Diagnostic workflows.

## Public entry points

```python
from ml4t.models import CrossSectionBatch, IPCAModel, IPCAConfig
from ml4t.models import LatentFactorForecastPipeline, ExpandingMeanFactorForecaster
```

Use exports from `ml4t.models`. Torch-backed models load lazily and require the `deep` extra;
Polars and `ml4t-specs` integrations require the `integration` extra.

## Source map

| Path | Responsibility |
|---|---|
| `src/ml4t/models/api.py` | Protocols shared across model families |
| `src/ml4t/models/types.py` | Finance-native batches, fitted state, forecasts, and weights |
| `src/ml4t/models/latent_factors/` | PCA, risk-premium PCA, IPCA, and conditional autoencoders |
| `src/ml4t/models/forecasters/` | Ex ante factor-premium forecasting |
| `src/ml4t/models/mappers/` | Mapping structural outputs to asset forecasts |
| `src/ml4t/models/stochastic_discount_factor/` | Weight-native SDF estimation |
| `src/ml4t/models/asset_prediction/` | Direct asset prediction models |
| `src/ml4t/models/portfolio/` | Linear, recurrent, and deep portfolio models |
| `src/ml4t/models/integration/` | Data, backtest, diagnostic, and artifact boundaries |
| `scripts/ci/` | Release, coverage, performance, and hardware qualification |

## Modeling constraints

- Preserve temporal and cross-sectional identities in every batch and output object.
- Keep structural estimation, forecasting, asset mapping, and allocation as explicit stages.
- Make stochastic training reproducible and checkpoint semantics observable.
- Keep optional heavy dependencies out of the core import path.
- Record model-family assumptions in the relevant reference page and test financial invariants, not
  only array shapes.

## Guide maintenance

Update this guide when a public model family, integration boundary, optional dependency, hardware
qualification path, documentation authority, or quality command changes. Keep research drafts,
current issue state, and private paper copies out of public guides.

## Quality commands

```bash
uv run ruff check src/ tests/ examples/ scripts/
uv run ruff format --check src/ tests/ examples/ scripts/
uv run ty check
uv run pytest tests/ -q --cov-report=json:coverage.json
uv run python scripts/ci/check_coverage.py coverage.json
uv run mkdocs build --strict
uv run python scripts/ci/readme_smoke.py --check-links --site site
uv build
```

## Maintainer-directed change batching

For our own fixes and agent work directed by the maintainer, use a bounded, coherent PR rather
than one PR per small defect or implementation step. One PR may close several related issues
when the changes serve the same user workflow, subsystem repair or compatibility objective and
can be reviewed and reverted together. Keep implementation, regressions, documentation and
follow-up repairs together; use focused commits and retain evidence for each defect. Do not
create separate issues or PRs merely for individual files, tests, assertions or platform variants.

Split unrelated changes, independently risky or breaking changes, separate ownership boundaries,
and work that needs independent release or rollback decisions. A general maintenance label alone
does not make a batch coherent. Reuse or safely consolidate existing owned submissions instead of
opening overlapping PRs; preserve contributor attribution, recoverable history and other owners'
active work. Do not rewrite or close someone else's work merely to reduce the queue count.

Run focused checks while iterating, then qualify the complete final revision with every applicable
required gate. Group related work before expensive CI; do not weaken checks, bypass review or
claim old-head checks qualify changed code. This maintainer-directed batching rule takes precedence
over a literal one-issue-per-PR reading of contributor intake guidance.
