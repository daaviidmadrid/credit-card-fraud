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
available in [01_eda.ipynb](notebooks/01_eda.ipynb). Reference models and bounded
cross-validation search are documented in
[02_model_experiments.ipynb](notebooks/02_model_experiments.ipynb).
The submitted LightGBM baseline scored **0.945680 public ROC AUC**;
optimized submission candidates remain local until separately approved for upload.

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

[02_model_experiments.ipynb](notebooks/02_model_experiments.ipynb) retains historical
baselines and optimization results while running fixed, comparable models rather
than repeating the earlier broad hyperparameter search.

The original 80/20 stratified split (seed 42) remains intact. This round reserves
15% of its development rows for an audit (seed 61), leaving **475,972 selection
rows**, **83,996 audit rows**, and **139,992 original holdout rows**. All candidates
use three identical selection folds (seed 11). Earlier full-development CV values
are historical references and cannot be compared directly with these smaller-pool
CV measurements.

Category vocabularies, numeric bins, spline bases, target encodings, and risk
boundaries are fitted inside training folds. Target encoding uses five additional
inner folds; `id` is excluded. Probability/raw-score, percentile-rank, and logit
averaging use aligned OOF arrays. Added complexity needs at least 0.0001 mean CV
AUC gain and improvement in two folds. Frozen challengers must improve audit AUC
to replace the current solution; original-holdout scores cannot retune weights.
The audit is protected for this round, but its rows appeared in prior development.

The study independently implements ideas from
[mzishran's V6 rank-fusion notebook](https://www.kaggle.com/code/mzishran/credit-card-fraud-rank-fusion-with-three-models?scriptVersionId=373566161).
The originally requested rank-diversity URL redirects to that notebook. Kaggle's
historical best **0.95567 public AUC** is not verified as V6's score. Its saved local
results use a different split. Older public prediction banks and score-informed
coefficients are excluded; their matching OOF provenance and reuse terms were not
established. Only original competition data is used for training and inference.

```sh
uv sync --locked --extra dev --extra eda --extra modeling --python 3.12
uv run --no-sync jupyter execute notebooks/02_model_experiments.ipynb --inplace --timeout=7200
```

The initial soft budget is 120 active minutes, reserving 35 minutes for final
validation and refitting. Caches under ignored `data/experiments/rank_diversity/`
are optional; missing artifacts are regenerated. Reference downloads are not
required to run the notebook. Detailed histories and ID-aligned arrays stay local.
Previous CSVs are preserved. New candidates are validated under ignored
`data/submissions/` and are never uploaded automatically. Rank-based or risk-envelope
scores are not calibrated fraud probabilities.

## Historical evaluation results

The official metric is **ROC AUC**. Submissions require the CSV header
`id,is_fraud`, with a probability for every test ID. These measurements use
139,992 validation rows containing 2,338 frauds; Average Precision is secondary.

| Model | Holdout ROC AUC | Average Precision | Fit seconds | Public Kaggle ROC AUC |
| --- | --- | --- | --- | --- |
| Dummy Classifier | 0.500000 | 0.016701 | 0.114 | Not submitted |
| Logistic Regression | 0.940388 | 0.497288 | 2.780 | 0.942560 |
| LightGBM | 0.944623 | 0.508079 | 10.208 | 0.945680 |
| CatBoost | 0.943706 | 0.511388 | 119.590 | Not submitted |

These reference scores and configurations remain unchanged. Reference LightGBM
improves holdout ROC AUC by **0.004235** over Logistic Regression; reference
CatBoost improves it by **0.003318** and has higher Average Precision. Fit times
are CPU wall-clock measurements, not hardware-independent benchmarks.

The bounded search measured 60 LightGBM and 16 CatBoost trials, nine engineered
feature-group sets, seven ablations, and 103 OOF mixtures. All 29 promoted or
comparison configurations use the same three development folds. The prior selection
used 80% risk-and-behavior LightGBM and 20% tuned
CatBoost with original features; all 24 original predictors remain.

| Prior selected candidate | CV ROC AUC | CV SD | Holdout ROC AUC | Holdout AP |
| --- | --- | --- | --- | --- |
| LightGBM, risk + behavior | 0.946613 | 0.002028 | 0.945160 | 0.515764 |
| CatBoost, original features | 0.945561 | 0.002089 | 0.944161 | 0.514971 |
| Frozen probability blend | 0.946717 | 0.002069 | 0.945287 | 0.517628 |

CV SD is the sample standard deviation across three folds. Relative to original
LightGBM, the blend gains **0.002041** mean CV ROC AUC and **0.000664**
holdout ROC AUC. Weights were frozen before holdout scoring. Its validated local
candidate is `data/submissions/optimized_ensemble_6abba2fe.csv`
(299,984 rows); it has not been submitted to Kaggle. The initial complete experiment
pass took 51.64 minutes, within the 75-minute soft budget. An independent full-data
refit reproduces all saved candidate probabilities exactly.

The blend's gain over the best individual is modest, and reused CV folds can
produce optimistic selection estimates. These results do not establish a global
optimum or prediction-time validity of historical and risk-score features.

## Controlled rank-diversity results

All rows below use the same selection folds and reserved audit described above.

| Approach | CV ROC AUC | CV SD | Audit ROC AUC |
| --- | --- | --- | --- |
| Current ensemble | 0.946656 | 0.002129 | 0.945486 |
| Reconstructed reference | 0.946212 | 0.001540 | 0.946272 |
| Best individual | 0.946454 | 0.002006 | 0.945200 |
| Best rank blend | 0.948085 | 0.001994 | 0.946382 |
| Best probability blend | 0.947854 | 0.002139 | 0.946114 |
| Best logit blend | 0.948115 | 0.002077 | 0.946220 |
| Frozen challenger | 0.948024 | 0.001880 | 0.946266 |

The selected logit blend uses **30% optimized LightGBM, 45.5% value/digit
logistic regression, and 24.5% XGBoost**. It gains **0.001367 CV AUC** and
**0.000779 audit AUC** over the current comparator. Original-holdout ROC AUC is
**0.946884** (current comparator: **0.945287**); this reused holdout cannot guide
selection. The best measured four-model blend adds only 0.000091 CV AUC, below
the complexity threshold, so the three-model challenger remains selected.

Validated local candidate: `data/submissions/rank_diversity_logit_8806506c.csv`
(299,984 rows). No new Kaggle submission or leaderboard score is available.

## Reproducibility

Experiments record input checksums, locked dependencies, parameters, seeds, fold
assignments, metrics, and fitting durations. Notebooks run from a clean kernel;
native libraries and hardware can still affect timing and floating-point results.
The final Kaggle notebook remains a planned, self-contained deliverable.

Credentials, raw datasets, model binaries, and generated submissions are excluded
from Git. Automated tests use small synthetic fixtures.

## Installation and development

Use **Python 3.12** and **uv 0.13.5**
([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).
Runtime dependencies provide tabular inspection and Kaggle acquisition. The `dev`
extra contains pytest and Ruff; the optional `eda` extra adds Matplotlib and
notebook execution tools; `modeling` adds scikit-learn, LightGBM, CatBoost, Optuna,
and CPU-only XGBoost.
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
├── data/                       # local, ignored
│   ├── raw/                    # original competition files and manifest
│   ├── experiments/            # trial histories and aligned OOF arrays
│   └── submissions/            # validated local candidates
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_experiments.ipynb
│   └── 03_final_submission.ipynb # planned
├── src/credit_card_fraud/
│   ├── __init__.py             # existing packaging scaffold
│   └── blending.py             # validated ranking/blending primitives
├── tests/
│   ├── test_acquisition.py
│   ├── test_audit.py
│   ├── test_blending.py
│   └── test_package.py
├── reports/
│   └── data_audit.md
└── scripts/
    ├── download_data.py
    └── audit_dataset.py
```

See [Development workflow](docs/development_workflow.md) for contribution practices.
