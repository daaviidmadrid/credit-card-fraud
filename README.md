# Credit Card Fraud Detection

A reproducible Machine Learning project for
[Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11).

## Overview

The objective is to predict fraudulent credit card transactions and compare
modeling approaches through reproducible experiments. The planned workflow uses
three notebooks: `01_eda.ipynb`, `02_model_experiments.ipynb`, and
`03_final_submission.ipynb`. The final notebook will be self-contained and runnable
on Kaggle without importing this repository's package or local scripts.

**Status:** competition requirements verified against official Kaggle sources.
Dataset acquisition and the structural audit are complete. Python packaging,
development checks, and CI configuration are in place. Exploratory analysis is
available in [01_eda.ipynb](notebooks/01_eda.ipynb). Baselines and boosted trees are
compared in [02_model_experiments.ipynb](notebooks/02_model_experiments.ipynb).
The submitted Logistic Regression baseline scored **0.942560 public ROC AUC**;
new submission candidates remain local until separately approved for upload.

See [Competition requirements and access](docs/competition_rules.md) for the verified
rules, deadlines, and access prerequisites.

## Dataset

The competition data is inspired by Credit Card Fraud Detection 2026. Officially
documented files are `train.csv` (target: `is_fraud`), `test.csv`, and
`sample_submission.csv`. The objective is to predict fraud probabilities for test
transactions.

The local audit covers **699,960 training rows**, **299,984 test rows**, and a
matching sample submission. Training contains **11,689 fraud cases (1.669953%)**.
The checked files have no parsed missing values, duplicate records or IDs, or
exact train/test ID or feature-vector overlap. See the
[full dataset audit](reports/data_audit.md) for schema,
checksums, validation details, limitations, and preliminary leakage hypotheses.

CC BY 4.0 and the competition's data-security and redistribution terms apply.
Original datasets remain local under ignored `data/`; competition data is never
uploaded to this repository.

## Dataset access and audit

Run commands from the repository root after installing the development environment.
Join the competition and accept its Rules using a Kaggle account. Supply
`KAGGLE_API_TOKEN` through secure environment configuration; never put its value in
source files, documentation, command history, or Git. For read-only home directories,
set a writable configuration directory outside the checkout first:

```sh
export KAGGLE_CONFIG_DIR="$(mktemp -d)"
```

After approving the download size, acquire and audit the original files:

```sh
uv run --no-sync python scripts/download_data.py
uv run --no-sync python scripts/audit_dataset.py
```

The downloader defaults to a **148,000,809-byte** metadata size cap. A larger source
requires renewed approval and an explicit `--max-total-bytes` value. It stages
downloads, verifies sizes, and records SHA-256 checksums in ignored
`data/raw/manifest.json`. Existing files are skipped only when their bytes, hashes,
and source creation metadata match; changed or unverified originals are preserved
and cause an error. This local manifest is not a Kaggle-published signature.

The two standalone scripts handle local acquisition and structural checks.
The offline audit verifies the manifest and writes aggregate statistics to
`reports/data_audit.md` and ignored `data/audit.json`. It preserves data and exports
no transaction samples. Fresh environments must download files when absent;
dataset files are not assumed to persist between environments.

## Exploratory analysis

[01_eda.ipynb](notebooks/01_eda.ipynb) examines class imbalance, feature associations,
train/test distributions, and validation risks using full-data aggregate outputs.
It runs offline after acquisition and does not train models or export transactions.
Install the optional notebook dependencies and execute from the repository root:

```sh
uv sync --locked --extra dev --extra eda --python 3.12
uv run --no-sync jupyter execute notebooks/01_eda.ipynb --inplace --timeout=300
```

The notebook verifies the documented checksums before analysis. Re-execution replaces
its saved aggregate outputs; review the diff before committing.

## Classification experiments

The modeling notebook compares Dummy Classifier, Logistic Regression, LightGBM,
and CatBoost on the same 80/20 stratified holdout (`random_state=42`). Logistic
Regression fits scaling and one-hot encoding within its training pipeline.
LightGBM learns category mappings from training rows; CatBoost handles categorical
features natively. All 24 predictors are retained and `id` is excluded.

Both boosted models use 600 fixed rounds, learning rate 0.05, seed 42, and four CPU
threads. No holdout-based early stopping, parameter search, or resampling is used.

```sh
uv sync --locked --extra dev --extra eda --extra modeling --python 3.12
uv run --no-sync jupyter execute notebooks/02_model_experiments.ipynb --inplace --timeout=1800
```

If a boosted model improves holdout ROC AUC, a fresh copy is refitted on all labeled
rows and saved as an ignored `data/submissions/` candidate. The notebook validates
its schema, ID order, and probabilities while preserving the original Logistic
Regression CSV. It does not upload to Kaggle.

## Evaluation and results

The official metric is **ROC AUC**. Submissions require the CSV header
`id,is_fraud`, with a probability for every test ID. These measurements use
139,992 validation rows containing 2,338 frauds; Average Precision is secondary.

| Model | Holdout ROC AUC | Average Precision | Fit seconds | Public Kaggle ROC AUC |
| --- | --- | --- | --- | --- |
| Dummy Classifier | 0.500000 | 0.016701 | 0.114 | Not submitted |
| Logistic Regression | 0.940388 | 0.497288 | 2.780 | 0.942560 |
| LightGBM | 0.944623 | 0.508079 | 10.208 | Not submitted |
| CatBoost | 0.943706 | 0.511388 | 119.590 | Not submitted |

LightGBM improves holdout ROC AUC by **0.004235** over Logistic Regression;
CatBoost improves it by **0.003318** and has the highest Average Precision.
LightGBM is selected by ROC AUC and refitted on all 699,960 labeled rows, producing
ignored `data/submissions/lightgbm_candidate.csv`. Fit times are measured CPU
wall-clock times on this environment, not hardware-independent benchmarks.

Single-holdout results do not establish split stability or prediction-time validity
of historical and risk-score features.

## Reproducibility — planned

Experiments will record data provenance and checksums, dependency versions,
configuration, random seeds, split strategy, code revision, reproduction commands,
and relevant hardware or nondeterminism limitations. Each notebook will run from a
clean kernel. The final Kaggle notebook will contain all required preparation,
modeling, and submission code; local acquisition and audit scripts remain optional
development utilities.

Credentials, raw datasets, model binaries, and generated submissions are excluded
from Git. Small synthetic fixtures will support automated tests.

## Installation and development

Use **Python 3.12** and **uv 0.13.5**
([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).
Runtime dependencies provide tabular inspection and Kaggle acquisition. The `dev`
extra contains pytest and Ruff; the optional `eda` extra adds Matplotlib and
notebook execution tools; `modeling` adds scikit-learn, LightGBM, and CatBoost.
`uv.lock` pins dependencies and artifact hashes.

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
errors, import ordering, and modernization rules. Tests verify packaging,
acquisition behavior, and audit calculations using synthetic data without Kaggle
credentials, competition files, or network access.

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
├── data/                       # local, ignored: originals, manifest, audit JSON
│   └── raw/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_experiments.ipynb
│   └── 03_final_submission.ipynb # planned
├── src/credit_card_fraud/
│   └── __init__.py             # existing packaging scaffold
├── tests/
│   ├── test_acquisition.py
│   ├── test_audit.py
│   └── test_package.py
├── reports/
│   └── data_audit.md
└── scripts/
    ├── download_data.py
    └── audit_dataset.py
```

See [Development workflow](docs/development_workflow.md) for contribution practices.
