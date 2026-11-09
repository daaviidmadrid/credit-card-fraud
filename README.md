# Credit Card Fraud Detection

A reproducible Machine Learning project for
[Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11).

## Overview

The objective is to predict fraudulent credit card transactions and compare
modeling approaches through reproducible experiments. The project will document
data understanding, validation design, model performance, and limitations.

**Status:** competition requirements verified against official Kaggle sources.
Python packaging, development checks, and CI configuration are in place.
Authentication and dataset access are pending. Data analysis, modeling, and
experiments are planned; no validated model results are available.

See [Competition requirements and access](docs/competition_rules.md) for the verified
rules, deadlines, and remaining access prerequisites.

## Dataset

The competition data is inspired by Credit Card Fraud Detection 2026. Officially
documented files are `train.csv` (target: `is_fraud`), `test.csv`, and
`sample_submission.csv`. The objective is to predict fraud probabilities for test
transactions.

No datasets have been downloaded. Full schema, file sizes, row counts, and class
balance remain unverified. CC BY 4.0 and the competition's data-security and
redistribution terms apply. Raw data will remain local under ignored `data/`;
competition datasets will not be redistributed through this repository.

## Machine Learning approach — planned

1. Explore data quality, target balance, and feature distributions.
2. Define validation splits appropriate to entity, duplicate, and temporal risks.
3. Establish a baseline, then compare feature engineering and model improvements.
4. Evaluate performance and document reproducible experiments and limitations.

Learned preprocessing, feature selection, and resampling will be fitted only on
training folds. A held-out evaluation set will support final local assessment.

## Evaluation and results

The official metric is **ROC AUC**. Submissions require the CSV header
`id,is_fraud`, with a probability for every test ID. Local validation design and
experiments remain planned.

| Experiment | Local validation | Kaggle score |
| --- | --- | --- |
| Baseline — planned | Pending | Not submitted |
| Model improvements — planned | Pending | Not submitted |

Scores will be added with experiment configuration and supporting evidence.

## Reproducibility — planned

Experiments will record data provenance and checksums, dependency versions,
configuration, random seeds, split strategy, code revision, reproduction commands,
and relevant hardware or nondeterminism limitations. Notebooks will be runnable
from a clean kernel, with reusable processing implemented in Python modules.

Credentials, raw datasets, model binaries, and generated submissions are excluded
from Git. Small synthetic fixtures will support automated tests.

## Installation and development

Use **Python 3.12** and **uv 0.13.5**
([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).
The package has no runtime dependencies. The `dev` extra contains pytest and Ruff;
`uv.lock` pins their transitive dependencies and artifact hashes.

```sh
git clone https://github.com/daaviidmadrid/credit-card-fraud.git
cd credit-card-fraud
uv sync --locked --extra dev --python 3.12
uv run --no-sync python -c "import credit_card_fraud"
```

Run these commands from the repository root:

```sh
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

To format code, run `uv run --no-sync ruff format .`. Ruff checks common Python
errors, import ordering, and modernization rules. Tests verify installed-package
imports and metadata without Kaggle credentials, data, or external services.

The locked setup installs the package in editable mode in ignored `.venv/`.
After changing dependency declarations, regenerate `uv.lock` with `uv lock` and
validate with `uv sync --locked --extra dev --python 3.12`. Commit the manifest and
lockfile together. The package uses the standard setuptools build backend and
can be built with `uv build`.

## Continuous integration

[CI](.github/workflows/ci.yml) runs on pull requests targeting `main` and pushes
to `main`. It uses Python 3.12, installs the locked development environment, and
runs Ruff linting, formatting checks, and pytest with read-only repository
permissions. No credentials or datasets are required. Local checks are separate
from GitHub Actions results; inspect the workflow run before merging.

## Project structure

Entries marked **planned** describe directories that will be introduced when
needed. Empty scaffolding is deferred until it has a concrete use.

```text
credit-card-fraud/
├── README.md
├── .gitignore
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   └── pull_request_template.md
├── docs/
│   ├── competition_rules.md
│   └── development_workflow.md
├── pyproject.toml              # package, dependency, and quality configuration
├── uv.lock                     # reproducible dependency resolution
├── data/                       # planned, ignored: local competition data
├── notebooks/                  # planned: exploratory analysis
├── src/credit_card_fraud/
│   └── __init__.py
├── tests/
│   └── test_package.py
├── configs/                    # planned: experiment configuration
├── reports/                    # planned: curated results and figures
├── scripts/                    # planned: project utilities
├── models/                     # planned, ignored: generated model artifacts
└── submissions/                # planned, ignored: generated predictions
```

See [Development workflow](docs/development_workflow.md) for contribution practices.
