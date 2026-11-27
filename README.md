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
The three-model logit ensemble scored **0.947940 public ROC AUC** on Kaggle,
up from **0.945680** for the LightGBM baseline. Kaggle accepted the ensemble
as submission **59012081**.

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

[02_model_experiments.ipynb](notebooks/02_model_experiments.ipynb) compares new
feature representations and independent blends against the submitted ensemble.
Earlier experiments and their measurements remain in the historical sections.

The original 80/20 stratified split (seed 42) remains intact. This round reserves
15% of its development rows for an audit (seed 61), leaving **475,972 selection
rows**, **83,996 audit rows**, and **139,992 original holdout rows**. All candidates
use three identical selection folds (seed 11). Earlier full-development CV values
are historical references and cannot be compared directly with these smaller-pool
CV measurements.

Category vocabularies, numeric bins, spline bases, target encodings, and risk
boundaries are fitted inside training folds. Target encoding uses five additional
inner folds; `id` is excluded. Probability/raw-score, percentile-rank, and logit
averaging use aligned OOF arrays. The new study requires at least 0.0002 mean CV
AUC gain and improvement in two folds, with a higher bar for hard ranking moves.
Frozen challengers must also improve audit and repeated CV AUC. The original
holdout allows a maximum AUC regression of 0.0002. Neither reserved partition
is used to tune features or weights, though both have prior project exposure.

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

Experiment caches in ignored `data/experiments/` validate the data, folds,
configuration, code, and prediction checksums. A fresh run regenerates missing
artifacts using the verified competition CSVs. Historical submissions stay in
ignored `data/submissions/`. Rank-based scores are intended for ROC AUC ranking;
probability calibration is outside the study.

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

## Earlier rank-diversity results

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

The submitted logit blend uses **30% optimized LightGBM, 45.5% value/digit
logistic regression, and 24.5% XGBoost**. It gains **0.001367 CV AUC** and
**0.000779 audit AUC** over the preceding LightGBM–CatBoost blend. Original-holdout ROC AUC was
**0.946884** versus **0.945287** for that earlier blend. The best measured four-model blend adds only 0.000091 CV AUC, below
the complexity threshold, so the three-model challenger remains selected.

The validated file `data/submissions/rank_diversity_logit_8806506c.csv` contains
299,984 scores. It received **0.947940 public ROC AUC** on Kaggle.

## Independent signal discovery

The study compares repetition counts and decimal patterns, cross-fitted risk
tables with hierarchical smoothing, spline interactions, and CPU RealMLP.
Each outer fold trains its own feature transforms. Signed logistic and ridge
ensembles fit on inner out-of-fold predictions. The audit and holdout are used
after freezing the recipes. An alternate split checks the frozen non-stacked
challenger when one meets the CV gain threshold.

The [Board Model](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556)
motivated bounded ranking corrections. Its reported 0.95687 uses public prediction
banks and score feedback. This project trains its own components and estimates
corrections using labeled development data.
[Yekenot's RealMLP experiment](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit?scriptVersionId=373501095)
motivated the optional CPU neural comparison using
[PyTabKit](https://github.com/dholzmueller/pytabkit).

To include both RealMLP experiments, install the optional CPU packages into an
ignored directory after running the locked modeling setup above:

```sh
uv pip install --python .venv/bin/python --target data/experiments/neural \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  'pytabkit==1.8.0' 'torch==2.9.1+cpu' 'numpy==2.5.4' 'pandas==3.1.1' \
  'scipy==1.18.1' 'scikit-learn==1.9.1'
PYTHONPATH="$PWD/data/experiments/neural" \
  uv run --no-sync jupyter execute notebooks/02_model_experiments.ipynb --inplace --timeout=7200
```

Without the optional packages, the notebook runs the classical models and blends.

| Method | CV ROC AUC | Audit ROC AUC | Original holdout ROC AUC |
| --- | ---: | ---: | ---: |
| Current ensemble | 0.948024 | 0.946266 | 0.946884 |
| Best new individual | 0.946144 | 0.944641 | 0.945223 |
| Best conventional blend | 0.948269 | 0.946382 | 0.947021 |
| Best rank extrapolation | 0.947960 | 0.946265 | 0.946959 |
| Best rank interpolation | 0.948289 | 0.946438 | 0.947084 |
| Best signed ensemble | 0.948180 | 0.946444 | 0.947119 |
| Best region correction | 0.948010 | 0.946348 | 0.946871 |
| Selected solution | 0.948269 | 0.946382 | 0.947021 |

The frozen challenger reached **0.948269 CV AUC** (+0.000246 over the current ensemble). Its gain on the alternate split was **+0.000239**. The audit change was **+0.000116** and the original holdout change was **+0.000138**.

The selected recipe uses **rank: Logistic all signals (25%)**. It produced a validated local candidate at `data/submissions/independent_signals_65fef67e.csv` with 299,984 scores. These are local measurements. The submitted model's public score remains **0.947940**. The audit and original holdout have prior project exposure.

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
