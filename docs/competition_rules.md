# Competition requirements and access

Verification attempted on **2026-11-09**. Competition-specific information below
is **unverified**: requests to the official overview, data, evaluation, rules, and
file-list endpoints were blocked by the environment proxy (`CONNECT` HTTP 403).
This is a network-policy failure, not evidence of a Kaggle account denial or an
invalid competition. Official CLI documentation was accessible.

## 1. Competition overview

| Item | Status |
| --- | --- |
| Name | Project-supplied: Playground Series S6E11 — Predicting Credit Card Fraud; official title unverified |
| Competition identifier | Project-supplied: `playground-series-s6e11`; official existence/status unverified |
| Organizer | Unverified |
| Competition type/category | Unverified; not inferred from the supplied series name |
| Prizes | Unverified; no prize or eligibility claim is made |

The intended project is a reproducible credit card fraud detection solution.
The official competition specification must be checked before implementation.

## 2. Problem definition

Fraud prediction is the project objective supplied for this repository. The exact
prediction target, column name, label meanings, task formulation, and required
prediction representation are **unverified**. Do not assume a target column or
binary probability output until confirmed by the competition documentation.

## 3. Dataset description

Source dataset, generation method, feature definitions, sizes, row counts, class
balance, identifiers, and train/test relationships are **unverified**.

| Required role | Verified filename and availability |
| --- | --- |
| Training dataset | Unverified; no file listing retrieved |
| Test dataset | Unverified; no file listing retrieved |
| Sample submission | Unverified; no file listing retrieved |

No competition data was downloaded. Filenames must come from the official Data
page or a successful CLI file listing, not assumptions about common conventions.

## 4. Evaluation metric

The metric, optimization direction, leaderboard split, and scoring procedure are
**unverified**. No metric has been selected on behalf of the competition.

## 5. Submission requirements

File format, identifier and target columns, row order, whether scores or labels
are required, daily submission limits and reset time, final selection limits,
and any runtime restrictions are **unverified**. Validate these against the
Evaluation page, Rules, and official sample submission before producing files.
No predictions or submissions were created.

## 6. Important dates

Start date, entry deadline, team-merger deadline, and final submission deadline
are **unverified**, including their time zones. Do not infer dates from the series
identifier. Record the official timestamps and time zones when access is restored.

## 7. Participation rules

Eligibility, account/identity requirements, team size and merger restrictions,
data licensing/redistribution, private sharing, solution publication obligations,
and prize conditions are **unverified**. Permission to use external data or
pretrained models is also **unverified**; neither is approved by this document.

Whether this competition requires manual rule acceptance, and whether the project
owner has already accepted, could not be determined. The owner must inspect the
Rules and join flow while signed in, and accept applicable terms personally if
prompted. CLI authentication does not establish competition eligibility or rule
acceptance. Do not bypass either authentication or access restrictions.

## 8. Data access instructions

1. Permit `www.kaggle.com` (competition pages) and `api.kaggle.com` (the installed
   SDK's production endpoint) in the environment network settings. Preserve
   existing entries. If redirects require another host, verify it before adding.
2. Sign in to Kaggle and review the official competition pages and join flow.
3. Configure authentication securely. The official CLI documentation supports
   `kaggle auth login`, `KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, or legacy
   `~/.kaggle/kaggle.json` credentials. Generate a token under
   [Kaggle API settings](https://www.kaggle.com/settings/api) if needed. Never paste
   tokens into chat, documentation, shell history, or Git; use secure injection.
   Credential files must remain outside the checkout with restrictive permissions.
4. In an environment with a read-only home directory, set `KAGGLE_CONFIG_DIR` to
   a writable private directory outside the checkout and prefer secure
   `KAGGLE_API_TOKEN` injection. Changing that directory does not relocate the
   SDK's default token/OAuth files under `~/.kaggle/`.
5. Activate the environment containing the CLI and list metadata only:

   ```sh
   kaggle --version
   kaggle competitions files playground-series-s6e11
   ```

   Follow pagination if a page token is returned. This lists files without
   downloading their contents. Record names and sizes and identify the training,
   test, and sample-submission roles from the official descriptions.
6. Resolve any account or rule-acceptance error through Kaggle's signed-in UI.
   Request approval before downloading large datasets; keep approved downloads
   under ignored `data/` and record checksums. No download command was executed.

Current checks found no Kaggle credential variables or standard credential files,
and no configured environment credential bindings. The CLI file-list command
exited with an authentication-required message. Dataset access remains unverified
because both network access and authentication are unresolved.

## 9. Reproducibility considerations

The task environment uses Python **3.12.14**, pip, Git **2.52.0**, and uv
**0.13.5**. Git identity and repository access are configured. Kaggle CLI
**2.2.5** is installed in an external virtual environment; its package metadata
requires Python **3.11+**. Installation also required **six 1.17.0** to resolve
an undeclared runtime import. A writable `KAGGLE_CONFIG_DIR` was needed to run the
CLI with a read-only home. `kaggle --version`, command help, and `pip check` passed;
authenticated access did not.

These are tooling observations, not the project's finalized dependency policy.
Future experiments must record data provenance/checksums, dependency versions,
configuration, seeds, split strategy, code revision, commands, and limitations.
Fit learned transformations only within training folds and check duplicate,
entity, and temporal leakage risks. No model or pipeline was implemented here.

## 10. Official references

Competition links below are verification targets; their content was inaccessible
during this review:

- [Competition overview](https://www.kaggle.com/competitions/playground-series-s6e11/overview)
- [Data](https://www.kaggle.com/competitions/playground-series-s6e11/data)
- [Evaluation](https://www.kaggle.com/competitions/playground-series-s6e11/overview/evaluation)
- [Rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules)

The following official documentation was retrieved successfully on 2026-11-09;
it verifies general tooling instructions, not this competition's requirements:

- [CLI installation and authentication](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md)
- [Competition file-list commands](https://github.com/Kaggle/kaggle-api/blob/main/docs/competitions.md)
