"""Audit synthetic frames and temporary CSV files without Kaggle or networking."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import audit_dataset as audit
from download_data import COMPETITION, FILES, sha256


@pytest.fixture
def frames():
    train = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "amount": [10.0, 10.0, None, 20.0],
            "category": ["a", "a", "b", None],
            "flag": [True, True, False, True],
            "hours_since_last_txn": [1.0, 1.0, 2.0, np.inf],
            "is_fraud": [0, 0, 1, 1],
        }
    )
    test = pd.DataFrame(
        {
            "id": [3, 4],
            "amount": [10.0, 5.0],
            "category": ["a", "c"],
            "flag": [True, False],
            "hours_since_last_txn": [1.0, 5.0],
        }
    )
    sample = pd.DataFrame({"id": [3, 4], "is_fraud": [0.1, 0.2]})
    return train, test, sample


def test_schema_and_missing_values(frames):
    train, _, _ = frames
    info = audit.schema(train)
    assert info["id"]["role"] == "identifier"
    assert info["is_fraud"]["role"] == "target"
    assert info["category"]["role"] == "categorical"
    assert info["amount"]["role"] == "numerical"
    assert info["flag"]["role"] == "boolean"
    assert info["hours_since_last_txn"]["temporal_candidate"]
    assert audit.missing_values(train)["amount"] == {"count": 1, "percentage": 25.0}


def test_target_counts_include_missing_and_unexpected_labels():
    stats = audit.target_distribution(pd.Series([0, 0, 1, np.nan, 2]))
    assert stats == {
        "legitimate": 2,
        "fraud": 1,
        "missing": 1,
        "unexpected": 1,
        "fraud_percentage_all_rows": 20.0,
        "legitimate_to_fraud_ratio": 2.0,
    }
    assert (
        audit.target_distribution(pd.Series([0, 0]))["legitimate_to_fraud_ratio"]
        is None
    )


def test_duplicate_and_train_test_consistency(frames):
    result = audit.audit_frames(*frames)
    duplicates = result["duplicates"]["train"]
    assert duplicates["full_row_repeats"] == 1
    assert duplicates["full_row_duplicate_members"] == 2
    assert duplicates["duplicate_ids"] == 1
    assert duplicates["feature_row_repeats"] == 1
    consistency = result["consistency"]
    assert consistency["overlapping_unique_ids"] == 1
    assert consistency["cross_split_unique_feature_rows"] == 1
    assert consistency["train_only_columns"] == ["is_fraud"]
    assert consistency["categorical"]["category"]["test_only_categories"] == 1
    assert consistency["feature_order_matches"]


def test_audit_does_not_modify_input(frames):
    originals = [frame.copy(deep=True) for frame in frames]
    assert audit.audit_frames(*frames) == audit.audit_frames(*frames)
    for frame, original in zip(frames, originals, strict=True):
        pd.testing.assert_frame_equal(frame, original)


def test_integrity_flags_are_aggregated(frames):
    train, _, _ = frames
    info = audit.integrity_summary(train)
    assert info["numerical"]["hours_since_last_txn"]["infinite"] == 1
    extra = pd.DataFrame({"amount_usd": [-5, -999, 3], "time_of_day_hour": [0, 24, 12]})
    info = audit.integrity_summary(extra)["numerical"]
    assert info["amount_usd"]["potential_invalid_negative"] == 2
    assert info["amount_usd"]["sentinel_candidates"] == 1
    assert info["time_of_day_hour"]["outside_candidate_bounds"] == 1


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1, "invalid"])
def test_submission_rejects_invalid_probability(frames, value):
    _, test, sample = frames
    sample["is_fraud"] = sample["is_fraud"].astype(object)
    sample.loc[0, "is_fraud"] = value
    result = audit.validate_submission(sample, test)
    assert not result["valid"]
    assert result["invalid_probabilities"] == 1


def test_submission_alignment_and_schema(frames):
    _, test, sample = frames
    assert audit.validate_submission(sample, test)["valid"]
    assert not audit.validate_submission(sample.iloc[::-1], test)["id_order_matches"]
    assert not audit.validate_submission(sample.iloc[:1], test)["row_count_matches"]
    assert not audit.validate_submission(sample[["is_fraud", "id"]], test)[
        "columns_correct"
    ]
    assert not audit.validate_submission(sample.drop(columns="is_fraud"), test)["valid"]


def test_missing_target_rejected(frames):
    train, test, sample = frames
    with pytest.raises(ValueError, match="must contain is_fraud"):
        audit.audit_frames(train.drop(columns="is_fraud"), test, sample)


def test_dtype_mismatch_and_missing_feature_reported(frames):
    train, test, sample = frames
    test = test.drop(columns="flag").copy()
    test["amount"] = test["amount"].astype("string")
    result = audit.audit_frames(train, test, sample)["consistency"]
    assert result["train_only_features"] == ["flag"]
    assert "amount" in result["dtype_differences"]
    assert result["cross_split_unique_feature_rows"] is None


def test_exact_target_copy_flagged(frames):
    train, test, sample = (frame.copy() for frame in frames)
    train["copied_label"] = train["is_fraud"]
    test["copied_label"] = [0, 0]
    result = audit.audit_frames(train, test, sample)
    assert "copied_label" in result["leakage_candidates"]["exact_target_or_complement"]


def write_files(directory, frames):
    records = {}
    for name, frame in zip(FILES, frames, strict=True):
        path = directory / name
        frame.to_csv(path, index=False)
        records[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (directory / "manifest.json").write_text(
        json.dumps({"competition": COMPETITION, "files": records})
    )


def test_file_audit_and_public_report_do_not_export_transactions(tmp_path, frames):
    train, test, sample = (frame.copy() for frame in frames)
    private_value = "RAW_TRANSACTION_VALUE_MUST_NOT_APPEAR"
    train.loc[2, "category"] = private_value
    write_files(tmp_path, (train, test, sample))
    before = {name: sha256(tmp_path / name) for name in FILES}
    report = audit.audit_directory(tmp_path)
    text = audit.render_report(report)
    assert private_value not in text + json.dumps(report)
    for field in ("git_revision", "working_tree_modified"):
        assert field in report["reproducibility"]
        assert field not in text
    assert report["dimensions"]["train"]["rows"] == 4
    assert before == {name: sha256(tmp_path / name) for name in FILES}


def test_file_tampering_rejected(tmp_path, frames):
    write_files(tmp_path, frames)
    (tmp_path / "train.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="Integrity verification failed"):
        audit.audit_directory(tmp_path)


def test_missing_manifest_rejected(tmp_path):
    with pytest.raises(ValueError, match="run the downloader first"):
        audit.audit_directory(tmp_path)


def test_duplicate_csv_headers_rejected(tmp_path, frames):
    write_files(tmp_path, frames)
    path = tmp_path / "train.csv"
    path.write_text("id,amount,amount,is_fraud\n1,2,3,0\n")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["files"]["train.csv"] = {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate column names"):
        audit.audit_directory(tmp_path)


def test_report_cannot_overwrite_raw_files(tmp_path, monkeypatch, capsys):
    original = tmp_path / "train.csv"
    original.write_bytes(b"preserve original bytes")
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--data-dir", str(tmp_path), "--report", str(original)],
    )
    with pytest.raises(SystemExit) as error:
        audit.main()
    assert error.value.code == 1
    assert "outside the raw-data directory" in capsys.readouterr().err
    assert original.read_bytes() == b"preserve original bytes"
