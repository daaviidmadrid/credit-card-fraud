# Competition requirements and access

Requirements verified on **2026-11-09** using official Kaggle competition
metadata and page content. Kaggle network connectivity works. Authentication,
competition entry, and data acquisition were verified on **2026-11-10**. See the
[dataset audit](../reports/data_audit.md) for the downloaded files' aggregate
statistics, schema, checksums, and limitations.

## 1. Competition overview

| Item | Verified requirement |
| --- | --- |
| Name | Predicting Credit Card Fraud — Playground Series, Season 6 Episode 11 |
| Identifier | `playground-series-s6e11` |
| Host / organizer | Kaggle |
| Sponsor | Google LLC |
| Category | Playground |

The project objective is a reproducible fraud classification solution evaluated
under the competition requirements.

## 2. Problem definition

Predict the probability that a credit card transaction is fraudulent. The target
column is **`is_fraud`**. Each test-set `id` requires a predicted probability.

## 3. Dataset description

The training and test datasets are inspired by
[Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026).
Their feature distributions are close to, but not identical to, the original.

| Documented file | Role |
| --- | --- |
| `train.csv` | Training data with `is_fraud` as the target |
| `test.csv` | Test data requiring probabilities for `is_fraud` |
| `sample_submission.csv` | Example of the required submission format |

Names and roles match the official Data page and authenticated file listing.
The three originals are stored locally under ignored `data/raw/`; their sizes,
checksums, inferred schema, dimensions, and class balance are recorded in the
dataset audit. No raw transaction records are included in public documentation.

## 4. Evaluation metric

Submissions are evaluated using **ROC AUC**: the area under the receiver operating
characteristic curve between predicted probabilities and observed targets.
Higher scores are better. See the [validation strategy](methodology.md#14-validation-strategy)
for the local evaluation design.

## 5. Submission requirements

Submit a CSV containing a header and one probability for every test-set `id`:

```csv
id,is_fraud
```

Follow the official sample submission layout when it is available locally.
The limits are **10 submissions per day** and **2 final submissions** selected
for judging. The [README](../README.md#verified-kaggle-results) lists verified submissions.

## 6. Important dates

| Event | Official time (UTC) | Europe/Madrid |
| --- | --- | --- |
| Start | 2026-11-01 00:00 | 2026-11-01 01:00 |
| Entry deadline | 2026-11-30 23:59 | 2026-12-01 00:59 |
| Team-merger deadline | 2026-11-30 23:59 | 2026-12-01 00:59 |
| Final submission deadline | 2026-11-30 23:59 | 2026-12-01 00:59 |

The official Timeline and metadata establish these dates. The organizers reserve
the right to update the timeline; recheck it before time-sensitive actions.

## 7. Participation rules

- **Entry and teams:** registration and agreement to the Rules are required.
  Use one Kaggle account and join only one team. Maximum team size is **3**.
  Mergers must meet the deadline and the combined submission-count limit stated
  in the Rules. Eligibility, age, residency, and sanctions provisions apply.
- **Prizes:** first, second, and third place receive a choice of Kaggle merchandise.
  Merchandise is awarded only once per person in the series; previous winners
  are skipped in favor of the next team. Winners must fulfill the Rules' code,
  documentation, eligibility, and prize-acceptance obligations.
- **External data and models:** permitted unless the host specifically prohibits
  them. External data must be publicly and equally accessible at no cost or meet
  the host's reasonableness criteria. Models and data must satisfy accessibility,
  minimal-cost, and applicable licensing requirements.
- **Data licence:** CC BY 4.0 applies. The Rules also require protecting the data
  from access by people who have not agreed to the Rules and prohibit providing
  it to nonparticipants. Respect attribution and competition terms; keep raw data
  out of this public repository.
- **Code sharing:** private sharing between teams is prohibited during the
  competition, subject to the Rules' merger exceptions. Publicly shared competition
  code must also be shared through the associated Kaggle forum or notebooks and
  meet the Rules' OSI-approved licensing requirements allowing commercial use.

These summarize the official Rules; the full terms govern participation.
Kaggle reports the configured account as entered in this competition. Individual
eligibility, team membership, and the acceptance record were not separately
inspected; authentication alone does not establish those details.

## 8. Data access instructions

Kaggle authentication, file listing, and downloads succeeded using the existing
secure environment configuration. No credential values are stored in the project.
To reproduce acquisition in another environment:

1. Sign in to Kaggle, review the Rules, and complete the competition's join flow
   if needed. The owner must accept applicable terms personally.
2. Generate an API token under [Kaggle API settings](https://www.kaggle.com/settings/api)
   and inject it as `KAGGLE_API_TOKEN` through secure environment configuration.
   Never put its value in chat, documentation, shell history, or Git. Keep any
   credential files outside the checkout with restrictive permissions.
3. If the home directory is read-only, use a writable private `KAGGLE_CONFIG_DIR`
   outside the checkout. This setting does not relocate default token/OAuth files
   under `~/.kaggle/`. See the official authentication reference for alternatives.
4. List file metadata without downloading contents:

   ```sh
   kaggle competitions files playground-series-s6e11
   ```

   Follow pagination and confirm names and sizes. Obtain approval before dataset
   downloads; store approved data under ignored `data/` and record checksums.

## 9. Reproducibility considerations

Future experiments must record data provenance, file checksums, dependency versions,
configuration, seeds, split strategy, code revision, commands, and limitations.
Fit learned transformations only within training folds and check duplicate,
entity, and temporal leakage risks. No model or pipeline was implemented here.

## 10. Official references

The official competition metadata and page-content API supplied the verified
requirements above. The corresponding human-readable pages are linked below.

- [Competition metadata](https://www.kaggle.com/api/v1/competitions/get/playground-series-s6e11)
- [Competition overview](https://www.kaggle.com/competitions/playground-series-s6e11/overview)
- [Timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/timeline)
- [Data](https://www.kaggle.com/competitions/playground-series-s6e11/data)
- [Evaluation](https://www.kaggle.com/competitions/playground-series-s6e11/overview/evaluation)
- [Prizes](https://www.kaggle.com/competitions/playground-series-s6e11/overview/prizes)
- [Rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules)
- [Page-content API](https://api.kaggle.com/v1/competitions.CompetitionApiService/ListCompetitionPages)
  (POST with `competitionName` set to `playground-series-s6e11`)
- [CLI installation and authentication](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md)
