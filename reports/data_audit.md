# Dataset audit

## 1. Dataset overview

Source: [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11). Originals remain in ignored `data/raw/` and match the local checksum manifest. No records or features were changed, and no models were trained.

## 2. Dataset dimensions

| File | Rows | Columns | File bytes | Deep memory bytes |
| --- | --- | --- | --- | --- |
| train.csv | 699960 | 26 | 98533176 | 286812405 |
| test.csv | 299984 | 25 | 41068069 | 120510815 |
| sample_submission.csv | 299984 | 2 | 8399564 | 4799876 |

Memory is the pandas deep estimate, including the index; peak process RAM was not measured.

## 3. Schema

| Column | Role | Train dtype | Test dtype |
| --- | --- | --- | --- |
| id | identifier | int64 | int64 |
| amount_usd | numerical | float64 | float64 |
| hours_since_last_txn | numerical | float64 | float64 |
| txn_count_last_24h | numerical | int64 | int64 |
| distance_from_home_km | numerical | float64 | float64 |
| card_age_months | numerical | int64 | int64 |
| customer_age | numerical | int64 | int64 |
| account_balance_usd | numerical | float64 | float64 |
| cvv_retry_count | numerical | int64 | int64 |
| velocity_score | numerical | float64 | float64 |
| time_of_day_hour | numerical | int64 | int64 |
| day_of_week | numerical | int64 | int64 |
| merchant_risk_score | numerical | float64 | float64 |
| prior_disputes | numerical | int64 | int64 |
| merchant_category | categorical | str | str |
| card_type | categorical | str | str |
| auth_method | categorical | str | str |
| channel | categorical | str | str |
| device_type | categorical | str | str |
| is_foreign_transaction | boolean | bool | bool |
| is_new_merchant | boolean | bool | bool |
| used_vpn | boolean | bool | bool |
| ip_country_mismatch | boolean | bool | bool |
| billing_shipping_mismatch | boolean | bool | bool |
| is_ai_generated_scam_attempt | boolean | bool | bool |
| is_fraud | target | float64 | — |

## 4. Fraud distribution

| Statistic | Value |
| --- | --- |
| legitimate | 688271 |
| fraud | 11689 |
| missing | 0 |
| unexpected | 0 |
| fraud_percentage_all_rows | 1.669953 |
| legitimate_to_fraud_ratio | 58.881940 |

Percentage uses all training rows; the ratio is legitimate:fraud. No balancing was performed.

## 5. Missing values

| Dataset | Missing cells | Affected columns |
| --- | --- | --- |
| train | 0 | 0 |
| test | 0 | 0 |
| sample_submission | 0 | 0 |

Columns with at least 10% missingness: none. Default pandas NA parsing was used; no imputation was applied.

## 6. Duplicates

| Dataset | Row repeats | ID repeats | Feature repeats | Missing IDs |
| --- | --- | --- | --- | --- |
| train | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 0 | 0 |
| sample_submission | 0 | 0 | 0 | 0 |

Repeats count rows beyond the first. Feature comparisons exclude identifiers and target; parsed missing values compare equal. No rows were removed.

## 7. Train/test consistency

| Check | Result |
| --- | --- |
| train_only_columns | ["is_fraud"] |
| test_only_columns | [] |
| train_only_features | [] |
| test_only_features | [] |
| target_in_train | True |
| target_in_test | False |
| feature_order_matches | True |
| dtype_differences | {} |
| overlapping_unique_ids | 0 |
| cross_split_unique_feature_rows | 0 |

| Categorical column | Test-only categories | Train-only categories |
| --- | --- | --- |
| merchant_category | 0 | 0 |
| card_type | 0 | 0 |
| auth_method | 0 | 0 |
| channel | 0 | 0 |
| device_type | 0 | 0 |

Cross-split overlap counts distinct common feature vectors after excluding identifiers and target. Comparison is unavailable when feature dtypes differ. No category values are exported.

## 8. Submission validation

Required columns: `id,is_fraud`; one probability per test ID.

| Check | Result |
| --- | --- |
| columns_correct | True |
| row_count_matches | True |
| rows | 299984 |
| id_order_matches | True |
| duplicate_ids | 0 |
| missing_ids | 0 |
| absent_test_ids | 0 |
| unexpected_ids | 0 |
| invalid_probabilities | 0 |
| valid | True |

Sample dtypes: `id`: int64, `is_fraud`: float64. Placeholder values were validated; no predictions were generated.

## 9. Data integrity

| Dataset | Infinite | Other numeric flags | String flags | Unexpected dtypes |
| --- | --- | --- | --- | --- |
| train | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 0 | 0 |
| sample_submission | 0 | 0 | 0 | 0 |

Screening covers infinities, -999/-9999 sentinels, negative amount/age/distance/duration/count/elapsed-hour candidates, hour/day-of-week bounds (0–23/0–6), blank or missing-like strings, and numeric-like strings. Flags may overlap and require domain validation. No values were changed.

## 10. Preliminary leakage risks

| Candidate group | Columns |
| --- | --- |
| identifiers | id |
| temporal | hours_since_last_txn, time_of_day_hour, day_of_week |
| entity_related | card_age_months, customer_age, account_balance_usd, merchant_risk_score, merchant_category, card_type, device_type, is_new_merchant |
| history_or_score | hours_since_last_txn, txn_count_last_24h, velocity_score, merchant_risk_score, prior_disputes, is_ai_generated_scam_attempt |
| exact_target_or_complement | none |

Identifiers may encode ordering or generation batches. Clock/elapsed-time fields do not establish chronology, and entity-related features do not establish entity-independent splits. Validate point-in-time availability and target derivation of history, score, and scam indicators. No features were removed; these are hypotheses, not confirmed leakage. Detailed exploration belongs in `01_eda.ipynb` (planned).

## 11. Reproduction

| File | Bytes | SHA-256 |
| --- | --- | --- |
| train.csv | 98533176 | 87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5 |
| test.csv | 41068069 | 10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0 |
| sample_submission.csv | 8399564 | 13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa |

| Field | Value |
| --- | --- |
| competition | playground-series-s6e11 |
| source | https://www.kaggle.com/competitions/playground-series-s6e11 |
| audit_date | 2026-11-10 |
| date_timezone | Europe/Madrid |
| python | 3.12.14 |
| dependencies | {"kaggle": "2.2.5", "numpy": "2.5.4", "pandas": "3.1.1", "six": "1.17.0"} |
| csv_options | pandas.read_csv(low_memory=False); default NA recognition and dtype inference |
| substantial_missing_threshold_percentage | 10.000000 |
| git_revision | 07eb206d451fa105e63ec084c1d38fe0cb2efe1a |
| working_tree_modified | True |

```sh
uv sync --locked --extra dev --python 3.12
uv run --no-sync python scripts/download_data.py
uv run --no-sync python scripts/audit_dataset.py
```

Follow the README authentication prerequisites before acquisition. Auditing is offline. The checksum manifest is a local integrity baseline, not a Kaggle signature. Fresh environments must acquire absent data. Statistics are deterministic for identical files and dependencies; execution date and code provenance may change.

## 12. Follow-up

- Validate feature provenance, entity relationships, point-in-time availability, and an evaluation strategy appropriate to class imbalance before modeling.
