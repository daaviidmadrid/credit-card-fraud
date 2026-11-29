# Predicting Credit Card Fraud

A reproducible machine learning project for Kaggle Playground Series S6E11.
The model ranks transactions by fraud risk using 24 predictors from a synthetic
credit card dataset. The binary target is `is_fraud`, and Kaggle evaluates
the ranking by ROC-AUC. Only **1.67%** of the 699,960 labeled rows are frauds.
The test file contains 299,984 transactions.

[Competition overview](https://www.kaggle.com/competitions/playground-series-s6e11) ·
[Technical methodology](docs/methodology.md) ·
[Exploratory analysis](notebooks/01_eda.ipynb) ·
[Model experiments](notebooks/02_model_experiments.ipynb)

## Verified Kaggle results

| Submitted model | Public ROC-AUC |
| --- | ---: |
| Logistic Regression | 0.942560 |
| LightGBM | 0.945680 |
| Three-model logit ensemble | 0.947940 |
| Independent signal ensemble | 0.948050 |
| **Five-fold RealMLP** | **0.951600** |

Submission **59114315** improved the previous best by **0.003550**.
The public leaderboard snapshot on 29 November 2026 placed it **1,181st
of 3,575 teams**. [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

![Public ROC-AUC increased from 0.942560 for logistic regression to 0.951600 for five-fold RealMLP.](docs/assets/kaggle-progression.svg)

## Five-fold RealMLP

```mermaid
flowchart TD
    accTitle: Selected five-fold RealMLP inference
    accDescr: Five fits use fold-local feature engineering. Each fit averages predictions from 16 RealMLP members, then the five fold probabilities are averaged.
    data["699,960 labeled rows"] --> cv["Five stratified folds"]
    cv --> features["Fit feature engineering within each fold"]
    features --> num["Numerical inputs with robust scaling and periodic embeddings"]
    features --> cat["Categorical inputs with one-hot encoding or learned embeddings"]
    num --> net["16 RealMLP members per fold<br/>512 → 256 → 128, SiLU"]
    cat --> net
    net --> mean["Mean member probability for each test row"]
    mean --> folds["Mean of the five fold probabilities"]
    folds --> output["299,984 fraud predictions"]
```

Each member trains for three epochs with Adam at learning rate 0.073 and
batch size 288. Standalone RealMLP led both frozen heterogeneous blends
on aligned five-fold ROC-AUC and Average Precision. It also led them on
both reserved partitions, with fewer model families in the inference path.

| Local validation protocol | Best model in the comparison | ROC-AUC |
| --- | --- | ---: |
| Matched three-fold development | 60:40 classical hierarchy and frequency-and-precision RealMLP, logit blend | 0.950004 mean |
| Aligned five-fold OOF | Standalone RealMLP | 0.950374 mean / 0.950305 pooled |
| Reserved audit, single refit | Standalone RealMLP control | 0.948789 |
| Original holdout, single refit | Standalone RealMLP control | 0.948813 |

The matched folds fit about 317,315 rows per fold. Each aligned five-fold
fit uses 559,968 rows, and final test predictions average the five fits. The
reserved scores come from separate single refits, and the public score comes
from Kaggle. [Validation and ensemble comparisons](docs/methodology.md#follow-up-neural-runs)

## Repository map

| Path | Purpose |
| --- | --- |
| [Exploratory notebook](notebooks/01_eda.ipynb) | Dataset distributions, associations, and leakage checks |
| [Modeling notebook](notebooks/02_model_experiments.ipynb) | Fold-safe training, comparisons, and candidate validation |
| [Methodology](docs/methodology.md) | Worked examples, exact settings, and measured results |
| [Dataset audit](reports/data_audit.md) | Schema, data integrity, and aggregate counts |
| [Data scripts](scripts/) | Verified acquisition, structural audit, and figure generation |
| [Blending helpers](src/credit_card_fraud/blending.py) | ID checks and probability, logit, and rank blending |
| [Tests](tests/) and [CI](.github/workflows/ci.yml) | Deterministic checks with synthetic fixtures |

## Reproduce locally

Use Python 3.12 and uv 0.13.5. Accept the competition rules and configure
Kaggle authentication as described in the [data access guide](docs/competition_rules.md#8-data-access-instructions).

```sh
uv sync --locked --extra dev --extra eda --extra modeling --python 3.12

uv run --no-sync python scripts/download_data.py
uv run --no-sync python scripts/audit_dataset.py
uv run --no-sync jupyter execute notebooks/01_eda.ipynb --inplace --timeout=900
uv run --no-sync jupyter execute notebooks/02_model_experiments.ipynb --inplace --timeout=7200

uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Competition files belong in ignored `data/raw/`. Verified caches under
`data/experiments/` speed up replay and can be rebuilt. Local submission
files live under `data/submissions/`. The modeling notebook documents the
optional CPU neural dependencies and the separate original-data comparison.
The planned final Kaggle notebook will package the selected inference workflow
for standalone execution.

## Further reading

The [methodology](docs/methodology.md) covers feature engineering, the model
math, the validation design, and unsuccessful experiments. Earlier results and
implementations are preserved in the notebook and in the
[rank-diversity revision](https://github.com/daaviidmadrid/credit-card-fraud/blob/38662d9957deac7b713645d0eab2fb6c698f2813/notebooks/02_model_experiments.ipynb)
and
[signal-discovery revision](https://github.com/daaviidmadrid/credit-card-fraud/blob/ea716a196869beb93e2f3cf3c307a6e0862d3ac8/notebooks/02_model_experiments.ipynb).
