"""Validate the private matched RealMLP export and compare development predictions."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_card_fraud.blending import (
    blend_predictions,
    percentile_ranks,
    validate_prediction_ids,
)

DATA_HASHES = {
    "train": "87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5",
    "test": "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0",
    "sample": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa",
}
CONTROL_SETTINGS_SHA = (
    "6724cc2a0db3d8cd6c51ff8fb7ed6de6bce23472e5ed3bec12db4b161b54fd8b"
)
HANDOFF_SHA = "877ccdfc7f5ff4787860f209154c16c8a505917b0428984f06c7d04dfadc6b89"
CLASSICAL = {
    "LightGBM": "Current LightGBM",
    "Value/digit logistic": "Value/digit logistic",
    "XGBoost": "XGBoost raw control",
}
THREE = "Three-model logit"
CURRENT = "Current ensemble"
NEURAL = "RealMLP"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_inputs(root):
    raw = root / "data/raw"
    for key, name in (
        ("train", "train"),
        ("test", "test"),
        ("sample", "sample_submission"),
    ):
        if file_sha(raw / f"{name}.csv") != DATA_HASHES[key]:
            raise ValueError(f"Competition file checksum mismatch: {name}.csv")
    train = pd.read_csv(raw / "train.csv", usecols=["id", "is_fraud"])
    test = pd.read_csv(raw / "test.csv", usecols=["id"]).id.to_numpy()
    sample = pd.read_csv(raw / "sample_submission.csv")
    if list(sample) != ["id", "is_fraud"] or len(test) != 299_984:
        raise ValueError("Unexpected competition submission schema.")
    validate_prediction_ids(sample.id, test)
    validate_prediction_ids(train.id, np.arange(699_960))
    labels = train.is_fraud.to_numpy()
    development, _ = train_test_split(
        train.id.to_numpy(), test_size=0.2, random_state=42, stratify=labels
    )
    ids, _ = train_test_split(
        development, test_size=0.15, random_state=61, stratify=labels[development]
    )
    folds = np.full(len(ids), -1, dtype=np.int8)
    for i, (_, rows) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=11).split(ids, labels[ids])
    ):
        folds[rows] = i
    if len(ids) != 475_972 or (folds < 0).any():
        raise ValueError("Unexpected matched fold layout.")
    return ids, folds, labels[ids], test


def scores(values, length):
    if (
        values.shape != (length,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError(f"Expected {length:,} finite scores in [0, 1].")
    return values


def evaluate(y, folds, prediction):
    results = [
        (
            roc_auc_score(y[folds == fold], prediction[folds == fold]),
            average_precision_score(y[folds == fold], prediction[folds == fold]),
        )
        for fold in np.unique(folds)
    ]
    auc, ap = np.array(results).T
    return dict(
        auc=float(auc.mean()),
        sd=float(auc.std(ddof=1)),
        ap=float(ap.mean()),
        auc_folds=auc.tolist(),
        ap_folds=ap.tolist(),
    )


def load_gpu(path, ids, folds, y, test_ids):
    """Verify exported bytes, order, and metrics without extracting archive paths."""
    with ZipFile(path) as bundle:
        names = bundle.namelist()
        expected = (
            "configuration.json",
            "metrics.json",
            "oof.npz",
            "test_predictions.npz",
            "submission.csv",
            "fold_01.npz",
            "fold_02.npz",
            "fold_03.npz",
        )
        if any(names.count(name) != 1 for name in expected):
            raise ValueError(
                "Use the complete flat ZIP produced by the matched notebook."
            )
        if any(bundle.getinfo(name).file_size > 64 * 1024**2 for name in expected):
            raise ValueError("An expected archive member is unexpectedly large.")
        config = json.loads(bundle.read("configuration.json"))
        metrics = json.loads(bundle.read("metrics.json"))
        if any(metrics.get(k) != v for k, v in config.items()):
            raise ValueError("Metrics and configuration files disagree.")
        settings = config["configuration"]
        if (config["protocol"], config["variant"]) != (
            "matched_three_fold",
            "reference_features",
        ):
            raise ValueError(
                "The comparison requires the original matched three-fold control."
            )
        if sha(json.dumps(settings, sort_keys=True).encode()) != CONTROL_SETTINGS_SHA:
            raise ValueError("RealMLP settings differ from the control.")
        versions = config["versions"]
        if not all(
            versions.get(k)
            for k in (
                "torch",
                "pytabkit",
                "scikit-learn",
                "pandas",
                "numpy",
                "pytorch-lightning",
            )
        ):
            raise ValueError("Missing dependency version metadata.")
        if versions["pytabkit"] != "1.8.0" or not (
            config["cuda"] and "T4" in config["gpu"]
        ):
            raise ValueError("Expected PyTabKit 1.8.0 on the reported CUDA T4 GPU.")
        expected_hashes = {
            "fit_rows": sha(ids.tobytes()),
            "fold": sha(folds.tobytes()),
            "test_ids": sha(test_ids.tobytes()),
            **DATA_HASHES,
        }
        for key, digest in expected_hashes.items():
            if config.get(f"{key}_sha256") != digest:
                raise ValueError(f"GPU metadata checksum mismatch: {key}")

        checked = {}
        for name in expected:
            digest = sha(bundle.read(name))
            key = f"{Path(name).stem}_sha256"
            if (
                name in {"oof.npz", "test_predictions.npz", "submission.csv"}
                and metrics.get(key) != digest
            ):
                raise ValueError(f"GPU artifact checksum mismatch: {name}")
            checked[name] = digest

        with np.load(io.BytesIO(bundle.read("oof.npz")), allow_pickle=False) as oof:
            validate_prediction_ids(oof["ids"], ids)
            np.testing.assert_array_equal(oof["folds"], folds)
            prediction = scores(oof["scores"], len(ids))
        with np.load(
            io.BytesIO(bundle.read("test_predictions.npz")), allow_pickle=False
        ) as test:
            validate_prediction_ids(test["ids"], test_ids)
            test_scores = scores(test["scores"], len(test_ids))

        result = evaluate(y, folds, prediction)
        test_by_fold = []
        member_rows = []
        if len(metrics["fold_metrics"]) != 3:
            raise ValueError("Expected exactly three fold metric records.")
        config_sha = sha(json.dumps(config, sort_keys=True).encode())
        for i, reported in enumerate(metrics["fold_metrics"]):
            mask = folds == i
            if reported["fold"] != i + 1 or reported["rows"] != int(mask.sum()):
                raise ValueError("Incorrect fold number or row count.")
            with np.load(
                io.BytesIO(bundle.read(f"fold_{i + 1:02d}.npz")), allow_pickle=False
            ) as fold:
                if fold["config_sha"].item() != config_sha:
                    raise ValueError(
                        "Fold checkpoint was produced with a different configuration."
                    )
                validate_prediction_ids(fold["val_ids"], ids[mask])
                validate_prediction_ids(fold["test_ids"], test_ids)
                np.testing.assert_array_equal(
                    scores(fold["scores"], int(mask.sum())), prediction[mask]
                )
                test_by_fold.append(
                    scores(fold["test_scores"], len(test_ids)).astype(np.float64)
                )
                members = scores(fold["member_aucs"], 16)
                seconds = float(fold["seconds"])
                if not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid recorded fitting duration.")

            np.testing.assert_allclose(
                [
                    reported["auc"],
                    reported["ap"],
                    reported["mean_member_auc"],
                    reported["member_auc_sd"],
                    reported["seconds"],
                ],
                [
                    result["auc_folds"][i],
                    result["ap_folds"][i],
                    members.mean(),
                    members.std(ddof=1),
                    seconds,
                ],
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_array_equal(reported["member_aucs"], members)
            member_rows.append(
                dict(
                    seconds=seconds,
                    member_mean=float(members.mean()),
                    member_max=float(members.max()),
                )
            )

        np.testing.assert_allclose(
            test_scores, np.mean(test_by_fold, axis=0), rtol=0, atol=1e-12
        )
        result["pooled_auc"] = float(roc_auc_score(y, prediction))
        np.testing.assert_allclose(
            [
                metrics["mean_fold_auc"],
                metrics["fold_auc_sd"],
                metrics["mean_fold_ap"],
                metrics["pooled_oof_auc"],
            ],
            [result[k] for k in ("auc", "sd", "ap", "pooled_auc")],
            rtol=0,
            atol=1e-12,
        )
        submission = pd.read_csv(io.BytesIO(bundle.read("submission.csv")))
        if list(submission) != ["id", "is_fraud"]:
            raise ValueError("Expected submission columns id,is_fraud.")
        validate_prediction_ids(submission.id, test_ids)
        np.testing.assert_allclose(
            scores(submission.is_fraud.to_numpy(), len(test_ids)),
            test_scores,
            rtol=0,
            atol=1e-15,
        )
    result.update(
        archive_sha256=file_sha(path),
        file_hashes=checked,
        handoff_fingerprint=config.get("notebook_code_sha256"),
        fingerprint_matches=config.get("notebook_code_sha256") == HANDOFF_SHA,
        settings=settings,
        versions=versions,
        gpu=config["gpu"],
        cuda=config["cuda"],
        fold_details=member_rows,
    )
    return prediction, test_scores, result


def read_classical(root, ids, folds, y):
    experiments = root / "data/experiments"
    prior = experiments / "rank_diversity"
    rank = json.loads((prior / "frozen_selection.json").read_text())
    parts = {}
    for name, key in CLASSICAL.items():
        record = prior / "cache" / f"{rank['record_keys'][key]}.npz"
        with np.load(record, allow_pickle=False) as cache:
            validate_prediction_ids(cache["ids"], ids)
            np.testing.assert_array_equal(cache["folds"], folds)
            parts[name] = scores(cache["predictions"], len(ids))
    signal = experiments / "independent_signals"
    summary = json.loads((signal / "summary.json").read_text())
    frozen = json.loads((signal / "frozen.json").read_text())
    if sha(json.dumps(frozen, sort_keys=True).encode()) != summary["signature"]:
        raise ValueError("Frozen classical configuration checksum mismatch.")
    if (sha(ids.tobytes()), sha(folds.tobytes())) != (
        frozen["selection_ids"],
        frozen["fold_ids"],
    ):
        raise ValueError("Frozen classical split differs.")
    trials = json.loads((signal / "trials.json").read_text())
    with np.load(signal / "selection_predictions.npz", allow_pickle=False) as cache:
        validate_prediction_ids(cache["ids"], ids)
        np.testing.assert_array_equal(cache["folds"], folds)
        for name, key in (
            ("Risk logistic", "Logistic all signals"),
            (THREE, "Current ensemble"),
            (CURRENT, summary["selected"]["name"]),
        ):
            i, recipe = next(
                (i, row) for i, row in enumerate(trials) if row["name"] == key
            )
            parts[name] = scores(cache[f"scores_{i}"], len(ids))
            observed = evaluate(y, folds, parts[name])
            np.testing.assert_allclose(
                observed["auc_folds"], recipe["auc_folds"], rtol=0, atol=1e-12
            )

    for fold in range(3):
        mask = folds == fold
        three = blend_predictions(
            np.column_stack([parts[name][mask] for name in CLASSICAL]),
            [0.30, 0.455, 0.245],
            "logit",
        )
        np.testing.assert_allclose(three, parts[THREE][mask], rtol=1e-12, atol=1e-12)
        current = blend_predictions(
            np.column_stack([three, parts["Risk logistic"][mask]]), [0.75, 0.25], "rank"
        )
        np.testing.assert_allclose(
            current, parts[CURRENT][mask], rtol=1e-10, atol=1e-10
        )
    return parts


def recipes():
    """Declare a small grid before opening any reserved results."""
    output = []
    weights = (0.10, 0.20, 0.30, 0.40, 0.50)

    def add(group, models, mix, method):
        output.append(dict(group=group, models=models, weights=mix, method=method))

    for method in ("probability", "rank", "logit"):
        for share in weights:
            add("Current + RealMLP", (CURRENT, NEURAL), (1 - share, share), method)
        for other in (*CLASSICAL, "Risk logistic", THREE):
            for share in (0.25, 0.50, 0.75):
                add("Two components", (other, NEURAL), (1 - share, share), method)
    for neural in (0.20, 0.35, 0.50):
        for risk in (0.10, 0.20, 0.30):
            add(
                "Three-component hierarchy",
                (THREE, "Risk logistic", NEURAL),
                (1 - neural - risk, risk, neural),
                "rank",
            )
        for base in (
            (0.30, 0.455, 0.245, 0),
            (0.225, 0.34125, 0.18375, 0.25),
            (0.25, 0.25, 0.25, 0.25),
        ):
            for method in ("rank", "logit"):
                if all(base):
                    add(
                        "Direct five components",
                        (*CLASSICAL, "Risk logistic", NEURAL),
                        (*[(1 - neural) * p for p in base], neural),
                        method,
                    )
                else:
                    add(
                        "Direct classical + RealMLP",
                        (*CLASSICAL, NEURAL),
                        (*[(1 - neural) * p for p in base[:3]], neural),
                        method,
                    )
    for first, second in (
        ("LightGBM", "Risk logistic"),
        ("Value/digit logistic", "XGBoost"),
        ("LightGBM", "Value/digit logistic"),
    ):
        for neural in (0.33, 0.50):
            share = (1 - neural) / 2
            for method in ("rank", "logit"):
                add(
                    "Three direct components",
                    (first, second, NEURAL),
                    (share, share, neural),
                    method,
                )
    return output


def run_study(parts, y, folds):
    individual = {name: evaluate(y, folds, values) for name, values in parts.items()}
    baseline = np.array(individual[CURRENT]["auc_folds"])
    options = recipes()
    auc = np.empty((len(options), 3))
    ap = np.empty_like(auc)
    diversity = {}
    for fold in range(3):
        mask = folds == fold
        labels = y[mask]
        names = list(parts)
        matrix = np.column_stack([parts[name][mask] for name in names])
        ranks = percentile_ranks(matrix)
        bounded = np.clip(matrix, 1e-6, 1 - 1e-6)
        spaces = dict(
            probability=matrix, rank=ranks, logit=np.log(bounded) - np.log1p(-bounded)
        )
        neural = names.index(NEURAL)
        overlap = {}
        # A common review budget reveals different frauds among highly ranked rows.
        for i, name in enumerate(names):
            if name == NEURAL:
                continue
            top_n = labels.astype(bool) & (ranks[:, neural] >= 0.99)
            top_i = labels.astype(bool) & (ranks[:, i] >= 0.99)
            overlap[name] = dict(
                spearman=float(np.corrcoef(ranks[:, neural], ranks[:, i])[0, 1]),
                fraud_both=int((top_n & top_i).sum()),
                fraud_neural_only=int((top_n & ~top_i).sum()),
                fraud_other_only=int((~top_n & top_i).sum()),
            )
        diversity[str(fold + 1)] = overlap

        for i, recipe in enumerate(options):
            columns = [names.index(name) for name in recipe["models"]]
            prediction = spaces[recipe["method"]][:, columns] @ np.array(
                recipe["weights"]
            )
            if recipe["method"] == "logit":
                prediction = np.exp(-np.logaddexp(0, -prediction))
            auc[i, fold] = roc_auc_score(labels, prediction)
            ap[i, fold] = average_precision_score(labels, prediction)

    result_rows = [
        dict(
            recipe,
            auc=float(auc[i].mean()),
            sd=float(auc[i].std(ddof=1)),
            ap=float(ap[i].mean()),
            gain=float((auc[i] - baseline).mean()),
            auc_folds=auc[i].tolist(),
            ap_folds=ap[i].tolist(),
            fold_gains=(auc[i] - baseline).tolist(),
        )
        for i, recipe in enumerate(options)
    ]
    # Only weights are cross-fitted. Base-model OOF predictions for training folds
    # may depend on labels from the scored fold, so this is a sensitivity check.
    cross_fitted = []
    hierarchy = [
        i for i, row in enumerate(options) if row["group"] == "Current + RealMLP"
    ]
    for fold in range(3):
        earlier = [f for f in range(3) if f != fold]
        best = max(hierarchy, key=lambda i: auc[i, earlier].mean())
        cross_fitted.append(
            dict(
                fold=fold + 1,
                recipe=options[best],
                auc=float(auc[best, fold]),
                gain=float(auc[best, fold] - baseline[fold]),
            )
        )

    # Prefer the existing hierarchy with one tunable share. Require a positive
    # gain on every fold and a positive cross-fitted mean before exporting.
    simple = [
        result_rows[i]
        for i in hierarchy
        if result_rows[i]["gain"] >= 0.0001 and min(result_rows[i]["fold_gains"]) > 0
    ]
    winner = None
    if simple and np.mean([row["gain"] for row in cross_fitted]) > 0:
        winner = max(simple, key=lambda row: row["auc"])
    return dict(
        individual=individual,
        diversity=diversity,
        blends=result_rows,
        weight_cross_fit=cross_fitted,
        selected=winner,
    )


def write_preliminary(root, candidate, neural, test_ids):
    baseline_path = root / "data/submissions/independent_signals_65fef67e.csv"
    expected_hash = "5a2830ce6ae1925a26c1b966e5b6502f3eb8e6e790fbbae9cc28b5d2ec892d59"
    if file_sha(baseline_path) != expected_hash:
        raise ValueError("Prior verified submission checksum mismatch.")
    baseline = pd.read_csv(baseline_path)
    validate_prediction_ids(baseline.id, test_ids)
    parts = np.column_stack(
        [scores(baseline.is_fraud.to_numpy(), len(test_ids)), neural]
    )
    final = blend_predictions(parts, candidate["weights"], candidate["method"])
    label = sha(final.tobytes())[:8]
    path = root / "data/submissions" / f"preliminary_realmlp_{label}.csv"
    if not path.exists():
        pd.DataFrame({"id": test_ids, "is_fraud": final}).to_csv(
            path, index=False, mode="x"
        )
    saved = pd.read_csv(path)
    if list(saved) != ["id", "is_fraud"] or len(saved) != 299_984:
        raise ValueError("Unexpected preliminary submission format.")
    validate_prediction_ids(saved.id, test_ids)
    np.testing.assert_allclose(
        scores(saved.is_fraud.to_numpy(), len(test_ids)), final, atol=1e-15, rtol=0
    )
    return dict(
        path=str(path.relative_to(root)),
        sha256=file_sha(path),
        training_protocol="full classical refits + three selection-fold RealMLP fits",
    )


def compare(root, zip_path):
    ids, folds, labels, test_ids = read_inputs(root)
    neural, test, verification = load_gpu(zip_path, ids, folds, labels, test_ids)
    if not verification["fingerprint_matches"]:
        raise ValueError(
            f"The archive reports an unexpected code fingerprint: {verification['handoff_fingerprint']}"
        )
    classical = read_classical(root, ids, folds, labels)
    report = run_study(dict(classical, RealMLP=neural), labels, folds)
    report["verification"] = verification
    report["candidate"] = (
        write_preliminary(root, report["selected"], test, test_ids)
        if report["selected"]
        else None
    )
    output = root / "data/experiments/neural_integration"
    output.mkdir(parents=True, exist_ok=True)
    output_path = output / "comparison.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gpu_zip", type=Path, help="Original matched-three-fold Kaggle export ZIP"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    report = compare(args.project_root, args.gpu_zip)
    print(pd.DataFrame(report["individual"]).T[["auc", "sd", "ap"]].round(6))
    print("Selected:", report["selected"])
    print("Preliminary candidate:", report["candidate"])
