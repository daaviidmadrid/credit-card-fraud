"""Read-only structural auditing with aggregate output and no transaction samples."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype

from download_data import COMPETITION, FILES, sha256

TARGET = "is_fraud"
MISSING_THRESHOLD = 10.0


def schema(frame: pd.DataFrame) -> dict[str, dict]:
    """Describe inferred CSV types and semantic candidates without casting data."""
    result = {}
    for name, series in frame.items():
        if name == TARGET:
            role = "target"
        elif name == "id" or name.lower().endswith("_id"):
            role = "identifier"
        elif is_bool_dtype(series.dtype):
            role = "boolean"
        elif is_numeric_dtype(series.dtype):
            role = "numerical"
        elif is_string_dtype(series.dtype) or isinstance(
            series.dtype, pd.CategoricalDtype
        ):
            role = "categorical"
        else:
            role = "unexpected"
        result[name] = {
            "dtype": str(series.dtype),
            "role": role,
            "temporal_candidate": bool(re.search(r"date|time|hour|day", name, re.I)),
        }
    return result


def missing_values(frame: pd.DataFrame) -> dict[str, dict]:
    """Count parsed missing values using all rows as the percentage denominator."""
    return {
        name: {
            "count": int(frame[name].isna().sum()),
            "percentage": float(frame[name].isna().mean() * 100) if len(frame) else 0.0,
        }
        for name in frame
    }


def target_distribution(target: pd.Series) -> dict:
    """Summarize binary labels while retaining missing and unexpected-label counts."""
    legitimate = int(target.eq(0).sum())
    fraud = int(target.eq(1).sum())
    missing = int(target.isna().sum())
    return {
        "legitimate": legitimate,
        "fraud": fraud,
        "missing": missing,
        "unexpected": int(len(target) - legitimate - fraud - missing),
        "fraud_percentage_all_rows": float(100 * fraud / len(target))
        if len(target)
        else 0.0,
        "legitimate_to_fraud_ratio": float(legitimate / fraud) if fraud else None,
    }


def duplicate_summary(frame: pd.DataFrame) -> dict:
    """Count repeated rows beyond the first occurrence and all duplicate members."""
    identifiers = [
        name for name, info in schema(frame).items() if info["role"] == "identifier"
    ]
    features = [name for name in frame if name not in [*identifiers, TARGET]]
    return {
        "full_row_repeats": int(frame.duplicated().sum()),
        "full_row_duplicate_members": int(frame.duplicated(keep=False).sum()),
        "duplicate_ids": int(frame["id"].dropna().duplicated().sum()),
        "missing_ids": int(frame["id"].isna().sum()),
        "feature_row_repeats": int(frame.duplicated(subset=features).sum())
        if features
        else 0,
        "feature_row_duplicate_members": (
            int(frame.duplicated(subset=features, keep=False).sum()) if features else 0
        ),
        "excluded_columns": [*identifiers, *([TARGET] if TARGET in frame else [])],
    }


def validate_submission(sample: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Validate layout, identifier coverage/order, and probability placeholders."""
    if "id" not in test:
        raise ValueError("The test dataset must contain id.")
    result = {
        "columns_correct": list(sample.columns) == ["id", TARGET],
        "row_count_matches": len(sample) == len(test),
        "rows": len(sample),
    }
    if "id" in sample:
        result.update(
            id_order_matches=sample["id"]
            .reset_index(drop=True)
            .equals(test["id"].reset_index(drop=True)),
            duplicate_ids=int(sample["id"].dropna().duplicated().sum()),
            missing_ids=int(sample["id"].isna().sum()),
            absent_test_ids=len(set(test["id"].dropna()) - set(sample["id"].dropna())),
            unexpected_ids=len(set(sample["id"].dropna()) - set(test["id"].dropna())),
        )
    else:
        result["id_order_matches"] = False
    if TARGET in sample:
        probabilities = pd.to_numeric(sample[TARGET], errors="coerce")
        invalid = (
            probabilities.isna()
            | ~np.isfinite(probabilities)
            | probabilities.lt(0)
            | probabilities.gt(1)
        )
        result["invalid_probabilities"] = int(invalid.sum())
    else:
        result["invalid_probabilities"] = len(sample)
    result["valid"] = bool(
        result["columns_correct"]
        and result["row_count_matches"]
        and result["id_order_matches"]
        and result.get("duplicate_ids", 1) == 0
        and result.get("missing_ids", 1) == 0
        and result["invalid_probabilities"] == 0
    )
    return result


def integrity_summary(frame: pd.DataFrame) -> dict:
    """Flag numeric and string anomalies; domain checks remain preliminary."""
    numerical = {}
    suspicious_strings = {}
    for name, series in frame.items():
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            values = series.to_numpy(dtype=float, na_value=np.nan)
            finite = values[np.isfinite(values)]
            suspicious_negative = bool(
                re.search(r"amount|age|distance|duration|count|hours_since", name, re.I)
            )
            bounds = {"time_of_day_hour": (0, 23), "day_of_week": (0, 6)}.get(name)
            numerical[name] = {
                "infinite": int(np.isinf(values).sum()),
                "sentinel_candidates": int(np.isin(values, [-999, -9999]).sum()),
                "potential_invalid_negative": int((finite < 0).sum())
                if suspicious_negative
                else 0,
                "outside_candidate_bounds": (
                    int(((finite < bounds[0]) | (finite > bounds[1])).sum())
                    if bounds
                    else 0
                ),
            }
        elif is_string_dtype(series.dtype):
            strings = series.astype("string").str.strip().str.casefold()
            suspicious_strings[name] = {
                "blank_strings": int(strings.eq("").sum()),
                "missing_token_candidates": int(
                    strings.isin(
                        ["unknown", "n/a", "null", "none", "?", "missing"]
                    ).sum()
                ),
                "numeric_like_strings": int(
                    pd.to_numeric(strings, errors="coerce").notna().sum()
                ),
            }
    return {
        "numerical": numerical,
        "strings": suspicious_strings,
        "unexpected_dtypes": [
            name for name, info in schema(frame).items() if info["role"] == "unexpected"
        ],
    }


def audit_frames(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame) -> dict:
    """Audit frames without modifying them, fitting transformations, or using a model."""
    for name, frame in [
        ("train", train),
        ("test", test),
        ("sample_submission", sample),
    ]:
        if frame.empty or "id" not in frame or frame.columns.has_duplicates:
            raise ValueError(
                f"{name} must be nonempty with unique column names and id."
            )
    if TARGET not in train:
        raise ValueError("Training data must contain is_fraud.")
    frames = {"train": train, "test": test, "sample_submission": sample}
    schemas = {name: schema(frame) for name, frame in frames.items()}
    common = [name for name in train if name != TARGET and name in test]
    differences = {
        name: {"train": str(train[name].dtype), "test": str(test[name].dtype)}
        for name in common
        if train[name].dtype != test[name].dtype
    }
    feature_columns = [
        name for name in common if schemas["train"][name]["role"] != "identifier"
    ]
    overlap = None
    if feature_columns and not any(name in differences for name in feature_columns):
        overlap = len(
            train[feature_columns]
            .drop_duplicates()
            .merge(
                test[feature_columns].drop_duplicates(), on=feature_columns, how="inner"
            )
        )
    categorical = {}
    for name in common:
        if schemas["train"][name]["role"] == "categorical":
            train_values = set(train[name].dropna().unique())
            test_values = set(test[name].dropna().unique())
            categorical[name] = {
                "train_unique": len(train_values),
                "test_unique": len(test_values),
                "test_only_categories": len(test_values - train_values),
                "train_only_categories": len(train_values - test_values),
            }
    label_copies = []
    if train[TARGET].notna().all() and train[TARGET].isin([0, 1]).all():
        for name in feature_columns:
            if is_numeric_dtype(train[name].dtype) and (
                train[name].eq(train[TARGET]).all()
                or train[name].eq(1 - train[TARGET]).all()
            ):
                label_copies.append(name)
    return {
        "dimensions": {
            name: {
                "rows": len(frame),
                "columns": len(frame.columns),
                "memory_bytes": int(frame.memory_usage(index=True, deep=True).sum()),
            }
            for name, frame in frames.items()
        },
        "schema": schemas,
        "target": target_distribution(train[TARGET]),
        "missing": {name: missing_values(frame) for name, frame in frames.items()},
        "duplicates": {
            name: duplicate_summary(frame) for name, frame in frames.items()
        },
        "consistency": {
            "train_only_columns": [name for name in train if name not in test],
            "test_only_columns": [name for name in test if name not in train],
            "train_only_features": [
                name for name in train if name != TARGET and name not in test
            ],
            "test_only_features": [
                name for name in test if name != TARGET and name not in train
            ],
            "target_in_train": TARGET in train,
            "target_in_test": TARGET in test,
            "feature_order_matches": [name for name in train if name != TARGET]
            == [name for name in test if name != TARGET],
            "dtype_differences": differences,
            "categorical": categorical,
            "overlapping_unique_ids": len(
                set(train["id"].dropna()) & set(test["id"].dropna())
            ),
            "cross_split_unique_feature_rows": overlap,
        },
        "submission": validate_submission(sample, test),
        "integrity": {name: integrity_summary(frame) for name, frame in frames.items()},
        "leakage_candidates": {
            "identifiers": [
                name
                for name, info in schemas["train"].items()
                if info["role"] == "identifier"
            ],
            "temporal": [
                name
                for name, info in schemas["train"].items()
                if info["temporal_candidate"]
            ],
            "entity_related": [
                name
                for name in feature_columns
                if re.search(r"customer|merchant|card|account|device", name, re.I)
            ],
            "history_or_score": [
                name
                for name in feature_columns
                if re.search(r"score|prior|last_|scam|fraud|label|target", name, re.I)
            ],
            "exact_target_or_complement": label_copies,
        },
    }


def audit_directory(directory: Path) -> dict:
    """Require verified original files and attach local reproducibility metadata."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["competition"] != COMPETITION:
            raise ValueError("Wrong competition manifest.")
        file_info = {}
        frames = {}
        for name in FILES:
            path = directory / name
            record = manifest["files"][name]
            checksum = sha256(path)
            if path.stat().st_size != record["bytes"] or checksum != record["sha256"]:
                raise ValueError(f"Integrity verification failed for {name}.")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream))
            if len(header) != len(set(header)):
                raise ValueError(f"Duplicate column names in {name}.")
            try:
                frames[name] = pd.read_csv(path, low_memory=False)
            except (ValueError, pd.errors.ParserError):
                raise ValueError(f"Cannot parse {name} as CSV.") from None
            file_info[name] = {"bytes": path.stat().st_size, "sha256": checksum}
    except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError):
        raise ValueError(
            "Missing or invalid acquisition files/manifest; run the downloader first."
        ) from None
    report = audit_frames(*(frames[name] for name in FILES))
    report["files"] = file_info
    report["reproducibility"] = {
        "competition": COMPETITION,
        "source": f"https://www.kaggle.com/competitions/{COMPETITION}",
        "audit_date": datetime.now(ZoneInfo("Europe/Madrid")).date().isoformat(),
        "date_timezone": "Europe/Madrid",
        "python": platform.python_version(),
        "dependencies": {
            name: version(name) for name in ["pandas", "numpy", "kaggle", "six"]
        },
        "csv_options": "pandas.read_csv(low_memory=False); default NA recognition and dtype inference",
        "substantial_missing_threshold_percentage": MISSING_THRESHOLD,
    }
    root = Path(__file__).resolve().parents[1]
    try:
        report["reproducibility"]["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        report["reproducibility"]["working_tree_modified"] = bool(
            subprocess.check_output(
                ["git", "--no-optional-locks", "status", "--porcelain"],
                cwd=root,
                text=True,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        report["reproducibility"]["git_revision"] = None
    return report


def table(headers: list[str], rows: list[list]) -> str:
    """Render aggregate cells safely without exporting data frame records."""

    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            value = f"{value:.6f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def render_report(report: dict) -> str:
    """Render structural findings; statistical exploration belongs in the notebooks."""
    sections = [
        "# Dataset audit",
        "## 1. Dataset overview\n\nSource: [Predicting Credit Card Fraud]("
        + report["reproducibility"]["source"]
        + "). Originals remain in ignored `data/raw/` and match the local checksum manifest. No records or features were changed, and no models were trained.",
        "## 2. Dataset dimensions\n\n"
        + table(
            ["File", "Rows", "Columns", "File bytes", "Deep memory bytes"],
            [
                [
                    name + ".csv",
                    info["rows"],
                    info["columns"],
                    report["files"][name + ".csv"]["bytes"],
                    info["memory_bytes"],
                ]
                for name, info in report["dimensions"].items()
            ],
        )
        + "\n\nMemory is the pandas deep estimate, including the index; peak process RAM was not measured.",
        "## 3. Schema\n\n"
        + table(
            ["Column", "Role", "Train dtype", "Test dtype"],
            [
                [
                    name,
                    info["role"],
                    info["dtype"],
                    report["schema"]["test"].get(name, {}).get("dtype"),
                ]
                for name, info in report["schema"]["train"].items()
            ],
        ),
        "## 4. Fraud distribution\n\n"
        + table(["Statistic", "Value"], list(map(list, report["target"].items())))
        + "\n\nPercentage uses all training rows; the ratio is legitimate:fraud. No balancing was performed.",
    ]
    missing_rows = []
    affected = []
    substantial = []
    for dataset, columns in report["missing"].items():
        missing_rows.append(
            [
                dataset,
                sum(s["count"] for s in columns.values()),
                sum(s["count"] > 0 for s in columns.values()),
            ]
        )
        for name, stats in columns.items():
            if stats["count"]:
                affected.append([dataset, name, stats["count"], stats["percentage"]])
            if stats["percentage"] >= MISSING_THRESHOLD:
                substantial.append(f"{dataset}.{name}")
    missing_text = table(["Dataset", "Missing cells", "Affected columns"], missing_rows)
    if affected:
        missing_text += "\n\n" + table(
            ["Dataset", "Column", "Missing", "Missing %"], affected
        )
    sections.append(
        "## 5. Missing values\n\n"
        + missing_text
        + f"\n\nColumns with at least {MISSING_THRESHOLD:g}% missingness: "
        + (", ".join(substantial) or "none")
        + ". Default pandas NA parsing was used; no imputation was applied."
    )
    sections.append(
        "## 6. Duplicates\n\n"
        + table(
            ["Dataset", "Row repeats", "ID repeats", "Feature repeats", "Missing IDs"],
            [
                [
                    name,
                    stats["full_row_repeats"],
                    stats["duplicate_ids"],
                    stats["feature_row_repeats"],
                    stats["missing_ids"],
                ]
                for name, stats in report["duplicates"].items()
            ],
        )
        + "\n\nRepeats count rows beyond the first. Feature comparisons exclude identifiers and target; parsed missing values compare equal. No rows were removed."
    )
    consistency = report["consistency"]
    sections.append(
        "## 7. Train/test consistency\n\n"
        + table(
            ["Check", "Result"],
            [
                [
                    key,
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, (list, dict))
                    else value,
                ]
                for key, value in consistency.items()
                if key != "categorical"
            ],
        )
        + "\n\n"
        + table(
            ["Categorical column", "Test-only categories", "Train-only categories"],
            [
                [name, stats["test_only_categories"], stats["train_only_categories"]]
                for name, stats in consistency["categorical"].items()
            ],
        )
        + "\n\nCross-split overlap counts distinct common feature vectors after excluding identifiers and target. Comparison is unavailable when feature dtypes differ. No category values are exported."
    )
    sections.append(
        "## 8. Submission validation\n\nRequired columns: `id,is_fraud`; one probability per test ID.\n\n"
        + table(["Check", "Result"], list(map(list, report["submission"].items())))
        + "\n\nSample dtypes: "
        + ", ".join(
            f"`{name}`: {info['dtype']}"
            for name, info in report["schema"]["sample_submission"].items()
        )
        + ". Placeholder values were validated; no predictions were generated."
    )
    integrity_rows = []
    integrity_details = []
    for dataset, info in report["integrity"].items():
        numeric = info["numerical"]
        infinite = sum(stats["infinite"] for stats in numeric.values())
        other_numeric = sum(
            stats[key]
            for stats in numeric.values()
            for key in [
                "sentinel_candidates",
                "potential_invalid_negative",
                "outside_candidate_bounds",
            ]
        )
        string_flags = sum(sum(stats.values()) for stats in info["strings"].values())
        integrity_rows.append(
            [
                dataset,
                infinite,
                other_numeric,
                string_flags,
                len(info["unexpected_dtypes"]),
            ]
        )
        for name, stats in {**numeric, **info["strings"]}.items():
            flagged = {key: value for key, value in stats.items() if value}
            if flagged:
                integrity_details.append(
                    [dataset, name, json.dumps(flagged, sort_keys=True)]
                )
        for name in info["unexpected_dtypes"]:
            integrity_details.append([dataset, name, "unexpected dtype"])
    integrity_text = table(
        [
            "Dataset",
            "Infinite",
            "Other numeric flags",
            "String flags",
            "Unexpected dtypes",
        ],
        integrity_rows,
    )
    if integrity_details:
        integrity_text += "\n\n" + table(
            ["Dataset", "Column", "Flags"], integrity_details
        )
    sections.append(
        "## 9. Data integrity\n\n"
        + integrity_text
        + "\n\nScreening covers infinities, -999/-9999 sentinels, negative amount/age/distance/duration/count/elapsed-hour candidates, hour/day-of-week bounds (0–23/0–6), blank or missing-like strings, and numeric-like strings. Flags may overlap and require domain validation. No values were changed."
    )
    sections.append(
        "## 10. Preliminary leakage risks\n\n"
        + table(
            ["Candidate group", "Columns"],
            [
                [key, ", ".join(values) or "none"]
                for key, values in report["leakage_candidates"].items()
            ],
        )
        + "\n\nIdentifiers may encode ordering or generation batches. Clock/elapsed-time fields do not establish chronology, and entity-related features do not establish entity-independent splits. Validate point-in-time availability and target derivation of history, score, and scam indicators. No features were removed; these are hypotheses, not confirmed leakage. Detailed exploration belongs in `01_eda.ipynb` (planned)."
    )
    sections.append(
        "## 11. Reproduction\n\n"
        + table(
            ["File", "Bytes", "SHA-256"],
            [
                [name, info["bytes"], info["sha256"]]
                for name, info in report["files"].items()
            ],
        )
        + "\n\n"
        + table(
            ["Field", "Value"],
            [
                [
                    name,
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, dict)
                    else value,
                ]
                for name, value in report["reproducibility"].items()
                if name not in {"git_revision", "working_tree_modified"}
            ],
        )
        + "\n\n```sh\nuv sync --locked --extra dev --python 3.12\nuv run --no-sync python scripts/download_data.py\nuv run --no-sync python scripts/audit_dataset.py\n```\n\nFollow the README authentication prerequisites before acquisition. Auditing is offline. The checksum manifest is a local integrity baseline, not a Kaggle signature. Fresh environments must acquire absent data. Statistics are deterministic for identical files and dependencies; execution date and code provenance may change."
    )
    issues = []
    if report["target"]["missing"] or report["target"]["unexpected"]:
        issues.append("Resolve missing or unexpected training labels.")
    if substantial:
        issues.append(
            "Investigate columns meeting the substantial-missingness threshold."
        )
    if any(s["feature_row_repeats"] for s in report["duplicates"].values()):
        issues.append(
            "Investigate repeated feature vectors without automatically removing records."
        )
    if (
        consistency["overlapping_unique_ids"]
        or consistency["cross_split_unique_feature_rows"]
    ):
        issues.append(
            "Investigate train/test overlap before defining validation splits."
        )
    if (
        consistency["dtype_differences"]
        or consistency["train_only_features"]
        or consistency["test_only_features"]
        or consistency["target_in_test"]
    ):
        issues.append("Resolve train/test structural differences.")
    if not report["submission"]["valid"]:
        issues.append("Resolve submission-template validation failures.")
    if integrity_details:
        issues.append("Review the integrity flags against the source specification.")
    issues.append(
        "Validate feature provenance, entity relationships, point-in-time availability, and an evaluation strategy appropriate to class imbalance before modeling."
    )
    sections.append(
        "## 12. Follow-up\n\n" + "\n".join("- " + issue for issue in issues)
    )
    return "\n\n".join(sections) + "\n"


def main() -> None:
    """Write aggregate Markdown and ignored JSON reports from verified local files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_audit.md"))
    parser.add_argument("--json-output", type=Path, default=Path("data/audit.json"))
    args = parser.parse_args()
    try:
        if (
            args.report.resolve().is_relative_to(args.data_dir.resolve())
            or args.json_output.resolve().is_relative_to(args.data_dir.resolve())
            or args.report.resolve() == args.json_output.resolve()
        ):
            raise ValueError(
                "Report paths must be distinct and outside the raw-data directory."
            )
        report = audit_directory(args.data_dir)
        text = render_report(report)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
        args.json_output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Dataset audit failed: {exc}\n")
    print(
        f"Aggregate audit written to {args.report}; machine-readable output: {args.json_output}."
    )


if __name__ == "__main__":
    main()
