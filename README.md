# Credit Card Fraud Detection

A reproducible Machine Learning project for
[Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11).

## Overview

The objective is to predict fraudulent credit card transactions and compare
modeling approaches through reproducible experiments. The project will document
data understanding, validation design, model performance, and limitations.

**Status:** project setup and competition requirements documentation. Data analysis,
implementation, and experiments are planned; no validated model results are available.

See [Competition requirements and access](docs/competition_rules.md) for verification
status and access prerequisites. Competition-specific details remain unverified.

## Dataset — planned

Competition data has not been downloaded. Data schema, target definition, class
balance, licensing restrictions, and permitted use remain to be verified against
the official competition documentation. Raw data will remain local under ignored
`data/`; competition datasets will not be redistributed through this repository.

## Machine Learning approach — planned

1. Explore data quality, target balance, and feature distributions.
2. Define validation splits appropriate to entity, duplicate, and temporal risks.
3. Establish a baseline, then compare feature engineering and model improvements.
4. Evaluate performance and document reproducible experiments and limitations.

Learned preprocessing, feature selection, and resampling will be fitted only on
training folds. A held-out evaluation set will support final local assessment.

## Evaluation and results — planned

The official evaluation metric and submission format are pending verification.
Validation design and any decision-threshold selection will be documented before
comparing experiments.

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

## Installation — planned

There is no executable Python package or dependency manifest yet. Supported Python
versions, installation commands, and test commands will be documented when the
project implementation is introduced. No additional dependencies are needed to
review the current documentation.

## Project structure

The documentation and configuration below exist today. Entries marked **planned**
describe the intended layout and have not yet been created.

```text
credit-card-fraud/
├── README.md
├── .gitignore
├── .github/
│   └── pull_request_template.md
├── docs/
│   ├── competition_rules.md
│   └── development_workflow.md
├── pyproject.toml              # planned: package and dependency configuration
├── data/                       # planned, ignored: local competition data
├── notebooks/                  # planned: exploratory analysis
├── src/credit_card_fraud/       # planned: reusable Python modules
├── tests/                      # planned: tests and synthetic fixtures
├── configs/                    # planned: experiment configuration
├── reports/                    # planned: curated results and figures
├── models/                     # planned, ignored: generated model artifacts
└── submissions/                # planned, ignored: generated predictions
```

See [Development workflow](docs/development_workflow.md) for contribution practices.
