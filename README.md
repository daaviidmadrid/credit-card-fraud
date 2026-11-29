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
| **Independent signal ensemble** | **0.948050** |

The latest score is from submission **59016676**. Each point below is a
recorded public leaderboard result.

![Public ROC-AUC increased from 0.942560 for logistic regression to 0.948050 for the independent signal ensemble.](docs/assets/kaggle-progression.svg)

The best submitted model is also the selected local model. It achieved
**0.948269 CV ROC-AUC**, **0.946382 audit ROC-AUC**, and **0.947021 original
holdout ROC-AUC**. Its holdout Average Precision was **0.525940**.
The [results discussion](docs/methodology.md#16-experimental-results) compares
the models on matching partitions.

## From transactions to predictions

```mermaid
flowchart TD
    accTitle: Competition workflow
    accDescr: Verify and explore the data, fit features and models within folds, then freeze, refit, validate, and submit.
    raw["Competition CSVs"] --> checks["Verify schema and checksums"]
    checks --> eda["Explore fraud patterns"]
    eda --> cv["Fit features and models in CV folds"]
    cv --> blend["Freeze the ensemble and check reserved rows"]
    blend --> predict["Refit and validate test predictions"]
    predict --> kaggle["Kaggle submission"]
```

Feature preprocessing uses fitting rows. Development predictions guide model
selection, and the frozen ensemble is evaluated on the reserved audit and
original holdout before the final refit.

## Current ensemble

```mermaid
flowchart LR
    accTitle: Selected four-model ensemble
    accDescr: LightGBM, value and digit logistic regression, and XGBoost combine by logits. Their rank and the statistical-risk logistic rank combine at 75 and 25 percent.
    lgb["Optimized LightGBM"] -->|"30%"| logits["Weighted logit mean"]
    value["Value and digit Logistic Regression"] -->|"45.5%"| logits
    xgb["XGBoost"] -->|"24.5%"| logits
    logits --> a["Percentile ranks"]
    risk["Statistical-risk Logistic Regression"] --> b["Percentile ranks"]
    a -->|"75%"| final["Weighted rank score"]
    b -->|"25%"| final
```

The first three models combine in log-odds space. The final blend averages
their combined percentile ranking with the ranking from a logistic model that
uses repetition counts, rounding features, and conditional risk tables.
The two averaging stages act on different scales. The final score measures
relative rank, so a score of 0.8 represents a ranking value rather than an
estimated 80% fraud probability.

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
