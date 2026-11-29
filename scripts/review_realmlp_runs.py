"""Audit RealMLP run archives and evaluate frozen ensemble recipes."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from compare_realmlp import (
    DATA_HASHES,
    evaluate,
    file_sha,
    load_gpu,
    read_classical,
    read_inputs,
    scores,
    sha,
)
from credit_card_fraud.blending import (
    blend_predictions,
    percentile_ranks,
    validate_prediction_ids,
)

HANDOFF_V2 = "9fdd4f2571201d84ee43eaed24101c5e2181a277fcfdd5c2a9a7da6416e6f6a6"
HANDOFF_FINAL = "eddff1f8639518d3d823736fbb58d08d036635c45d713db548c141de1646f12c"
NEW_PRESETS = {
    "control": ("reference_features", 3, 16),
    "risk": ("risk", 3, 16),
    "risk_behavior": ("risk_behavior", 3, 16),
    "frequency_precision": ("frequency_precision", 3, 16),
    "six_epochs": ("reference_features", 6, 16),
    "members_32": ("reference_features", 3, 32),
}
FINAL_PRESETS = {
    "control": ("reference_features", 3, 16),
    "combined_a": ("combined_a", 3, 16),
    "combined_b": ("combined_b", 3, 16),
    "frequency_only": ("frequency_only", 3, 16),
    "precision_only": ("precision_only", 3, 16),
}
ROOT_DIR = Path("data/experiments/neural_integration")


def load_frozen(root):
    """Recover the fixed audit inputs on a checkout without a local manifest."""
    directory = root / ROOT_DIR
    manifest = directory / "frozen_candidates.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())

    archive = directory / "import/matched_three_fold_reference_features.zip"
    expected_archive_sha = (
        "dfc1b7290a524d4944d92bf4d5d9caf9f8c95b953adf95c278e1ce2dff3620f2"
    )
    if file_sha(archive) != expected_archive_sha:
        raise ValueError("The original matched RealMLP control archive changed.")
    with ZipFile(archive) as bundle:
        config = json.loads(bundle.read("configuration.json"))
    return {
        "selection_ids_sha256": config["fit_rows_sha256"],
        "reference_gpu_archive_sha256": expected_archive_sha,
        "reference_gpu_model_settings": config["configuration"],
        "candidate_A": {"weights": [0.60, 0.40]},
        "candidate_B": {"weights": [0.25, 0.25, 0.50]},
    }


def read_metadata(bundle, frozen, test_ids, protocol, preset):
    cfg = json.loads(bundle.read("configuration.json"))
    reported = json.loads(bundle.read("metrics.json"))
    if any(reported.get(k) != v for k, v in cfg.items()):
        raise ValueError("Run configuration differs from its metrics metadata.")
    fingerprints = {HANDOFF_V2: NEW_PRESETS, HANDOFF_FINAL: FINAL_PRESETS}
    available = fingerprints.get(cfg["notebook_code_sha256"], {})
    if preset not in available:
        raise ValueError("Unexpected notebook code fingerprint for this preset.")
    variant, epochs, members = available[preset]
    if (cfg["protocol"], cfg["preset"], cfg["variant"]) != (protocol, preset, variant):
        raise ValueError(
            "Run protocol or preset differs from the requested configuration."
        )
    model = dict(frozen["reference_gpu_model_settings"], n_ens=members, n_epochs=epochs)
    if cfg["configuration"] != model:
        raise ValueError("RealMLP settings differ from the frozen model and preset.")
    if cfg["versions"].get("pytabkit") != "1.8.0":
        raise ValueError("Expected PyTabKit 1.8.0.")
    for key, expected in dict(DATA_HASHES, test_ids=sha(test_ids.tobytes())).items():
        if cfg.get(f"{key}_sha256") != expected:
            raise ValueError(f"Input fingerprint mismatch: {key}")
    return cfg, reported


def checked_archive(bundle, names):
    if sorted(bundle.namelist()) != sorted(names):
        raise ValueError("Unexpected archive contents.")
    if any(item.file_size > 64 * 1024**2 for item in bundle.infolist()):
        raise ValueError("Unexpected size for an archive member.")
    corrupt = bundle.testzip()
    if corrupt:
        raise ValueError(f"ZIP CRC check failed for {corrupt}")


def checked_entry(bundle, name, expected):
    data = bundle.read(name)
    if sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return io.BytesIO(data)


def verify_cv(path, frozen, ids, labels, folds, test_ids, protocol, preset):
    """Rebuild all CV scores and means from checkpoint predictions."""
    count = 5 if protocol == "reference_five_fold" else 3
    checkpoints = [f"fold_{i + 1:02d}.npz" for i in range(count)]
    oof_name, test_name, csv_name = "oof.npz", "test_predictions.npz", "submission.csv"
    with ZipFile(path) as bundle:
        checked_archive(
            bundle,
            [
                "configuration.json",
                "metrics.json",
                oof_name,
                test_name,
                csv_name,
                *checkpoints,
            ],
        )
        cfg, metrics = read_metadata(bundle, frozen, test_ids, protocol, preset)
        if (cfg["fit_rows_sha256"], cfg["fold_sha256"]) != (
            sha(ids.tobytes()),
            sha(folds.tobytes()),
        ):
            raise ValueError("OOF row or fold fingerprint differs from the reference.")
        if cfg["fold_fit_rows"] != [int((folds != i).sum()) for i in range(count)]:
            raise ValueError("Unexpected fitting row counts.")
        with np.load(
            checked_entry(bundle, oof_name, metrics["oof_sha256"]), allow_pickle=False
        ) as of:
            validate_prediction_ids(of["ids"], ids)
            np.testing.assert_array_equal(of["folds"], folds)
            oof = scores(of["scores"], len(ids))
        with np.load(
            checked_entry(bundle, test_name, metrics["test_predictions_sha256"]),
            allow_pickle=False,
        ) as tf:
            validate_prediction_ids(tf["ids"], test_ids)
            test = scores(tf["scores"], len(test_ids))
        observed = evaluate(labels, folds, oof)
        observed["pooled_auc"] = roc_auc_score(labels, oof)
        np.testing.assert_allclose(
            [observed["auc"], observed["sd"], observed["ap"], observed["pooled_auc"]],
            [
                metrics["mean_fold_auc"],
                metrics["fold_auc_sd"],
                metrics["mean_fold_ap"],
                metrics["pooled_oof_auc"],
            ],
            atol=1e-12,
            rtol=0,
        )
        signature = sha(json.dumps(cfg, sort_keys=True).encode())
        fold_test = []
        members_count = cfg["configuration"]["n_ens"]
        if len(metrics["fold_metrics"]) != count:
            raise ValueError("Unexpected number of fold metrics.")
        for i, name in enumerate(checkpoints):
            mask = folds == i
            with np.load(
                checked_entry(bundle, name, metrics["checkpoint_sha256"][name]),
                allow_pickle=False,
            ) as cp:
                if cp["config_sha"].item() != signature:
                    raise ValueError(f"Configuration signature mismatch: {name}")
                validate_prediction_ids(cp["val_ids"], ids[mask])
                validate_prediction_ids(cp["test_ids"], test_ids)
                np.testing.assert_array_equal(cp["scores"], oof[mask])
                fold_test.append(
                    scores(cp["test_scores"], len(test_ids)).astype(np.float64)
                )
                members = cp["member_scores"]
                if members.shape != (members_count, int(mask.sum())):
                    raise ValueError("Unexpected member prediction matrix dimensions.")
                scores(members.ravel(), members.size)
                np.testing.assert_allclose(
                    members.mean(axis=0), oof[mask], atol=1e-7, rtol=1e-5
                )
                row = metrics["fold_metrics"][i]
                if row["rows"] != int(mask.sum()) or row["fold"] != i + 1:
                    raise ValueError("Checkpoint row count or fold number mismatch.")
                seconds = float(cp["seconds"])
                if not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid fitting time.")
                np.testing.assert_allclose(
                    [row["auc"], row["ap"], row["seconds"]],
                    [observed["auc_folds"][i], observed["ap_folds"][i], seconds],
                    atol=1e-12,
                    rtol=0,
                )
                aucs = [roc_auc_score(labels[mask], member) for member in members]
                aps = [
                    average_precision_score(labels[mask], member) for member in members
                ]
                for actual, expected in (
                    (aucs, row["member_aucs"]),
                    (aucs, cp["member_aucs"]),
                    (aps, row["member_aps"]),
                    (
                        [np.mean(aucs), np.std(aucs, ddof=1)],
                        [row["mean_member_auc"], row["member_auc_sd"]],
                    ),
                ):
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

        np.testing.assert_allclose(np.mean(fold_test, axis=0), test, atol=1e-12, rtol=0)
        submission = pd.read_csv(
            checked_entry(bundle, csv_name, metrics["submission_sha256"])
        )
        if list(submission) != ["id", "is_fraud"]:
            raise ValueError("Invalid submission columns.")
        validate_prediction_ids(submission.id, test_ids)
        np.testing.assert_allclose(
            scores(submission.is_fraud.to_numpy(), len(test_ids)),
            test,
            atol=1e-15,
            rtol=0,
        )
    observed.update(
        archive_sha256=file_sha(path),
        code_fingerprint=cfg["notebook_code_sha256"],
        versions=cfg["versions"],
        fitting_seconds=sum(row["seconds"] for row in metrics["fold_metrics"]),
        submission_sha256=metrics["submission_sha256"],
    )
    return oof, test, observed


def verify_reserved(root, path, frozen, test_ids):
    labels = pd.read_csv(
        root / "data/raw/train.csv", usecols=["is_fraud"]
    ).is_fraud.to_numpy()
    development, holdout = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels
    )
    selection, audit = train_test_split(
        development, test_size=0.15, random_state=61, stratify=labels[development]
    )
    if sha(selection.tobytes()) != frozen["selection_ids_sha256"]:
        raise ValueError("Reserved fitting IDs differ from the frozen selection pool.")
    signal = root / "data/experiments/independent_signals"
    rank = root / "data/experiments/rank_diversity"
    classical_summary = json.loads((signal / "summary.json").read_text())
    selected = next(
        i
        for i, row in enumerate(classical_summary["results"])
        if row["Approach"] == classical_summary["selected_label"]
    )
    outputs = {}
    with ZipFile(path) as bundle:
        checked_archive(
            bundle, ("configuration.json", "metrics.json", "audit.npz", "holdout.npz")
        )
        cfg, metrics = read_metadata(
            bundle, frozen, test_ids, "frozen_reserved", "control"
        )
        config_sha = sha(bundle.read("configuration.json"))
        for name, fit, ids in (
            ("audit", selection, audit),
            ("holdout", development, holdout),
        ):
            row = metrics["reserved_metrics"][name]
            if (row["fit_rows"], row["score_rows"]) != (len(fit), len(ids)):
                raise ValueError(f"Unexpected {name} partition sizes.")
            if (row["fit_ids_sha256"], row["score_ids_sha256"]) != (
                sha(fit.tobytes()),
                sha(ids.tobytes()),
            ):
                raise ValueError(f"Unexpected {name} partition IDs.")
            with np.load(
                checked_entry(bundle, f"{name}.npz", row["sha256"]), allow_pickle=False
            ) as archive:
                if archive["config_sha"].item() != config_sha:
                    raise ValueError(f"Unexpected {name} configuration signature.")
                validate_prediction_ids(archive["ids"], ids)
                neural = scores(archive["scores"], len(ids))
                np.testing.assert_array_equal(
                    scores(archive["member_aucs"], 16), row["member_aucs"]
                )
                seconds = float(archive["seconds"])
                if (
                    not np.isfinite(seconds)
                    or seconds <= 0
                    or seconds != row["seconds"]
                ):
                    raise ValueError(f"Invalid {name} fitting time.")
            with np.load(signal / f"{name}.npz", allow_pickle=False) as current:
                validate_prediction_ids(current["ids"], ids)
                baseline = scores(current[f"scores_{selected}"], len(ids))
            with np.load(rank / f"{name}_predictions.npz", allow_pickle=False) as old:
                validate_prediction_ids(old["ids"], ids)
                lightgbm = scores(old["model_3"], len(ids))
                value = scores(old["model_14"], len(ids))
            parts = {
                "Current": baseline,
                "A": blend_predictions(
                    np.column_stack([baseline, neural]),
                    frozen["candidate_A"]["weights"],
                    "logit",
                ),
                "B": blend_predictions(
                    np.column_stack([lightgbm, value, neural]),
                    frozen["candidate_B"]["weights"],
                    "logit",
                ),
                "C": neural,
            }
            results = {
                key: dict(
                    auc=roc_auc_score(labels[ids], part),
                    ap=average_precision_score(labels[ids], part),
                )
                for key, part in parts.items()
            }
            np.testing.assert_allclose(
                [results["C"]["auc"], results["C"]["ap"]],
                [row["auc"], row["ap"]],
                atol=1e-12,
                rtol=0,
            )
            for result in results.values():
                result["auc_gain"] = result["auc"] - results["Current"]["auc"]
                result["ap_gain"] = result["ap"] - results["Current"]["ap"]
            outputs[name] = results
    return dict(
        partitions=outputs,
        archive_sha256=file_sha(path),
        notebook_code_sha256=cfg["notebook_code_sha256"],
        versions=cfg["versions"],
    )


def five_fold_inputs(root):
    frame = pd.read_csv(root / "data/raw/train.csv", usecols=["id", "is_fraud"])
    ids, labels = frame.id.to_numpy(), frame.is_fraud.to_numpy()
    folds = np.full(len(ids), -1, dtype=np.int8)
    for i, (_, val) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(ids, labels)
    ):
        folds[val] = i
    return ids, labels, folds


def fold_blend(components, weights, method, folds):
    result = np.empty(len(folds))
    matrix = np.column_stack(components)
    for fold in np.unique(folds):
        keep = folds == fold
        result[keep] = blend_predictions(matrix[keep], weights, method)
    return result


def classical_hierarchy(parts, folds=None):
    def combine(columns, weights, method):
        if folds is None:
            return blend_predictions(np.column_stack(columns), weights, method)
        return fold_blend(columns, weights, method, folds)

    inner = combine(
        [parts["lightgbm"], parts["value_logistic"], parts["xgboost"]],
        [0.30, 0.455, 0.245],
        "logit",
    )
    outer = combine([inner, parts["risk_logistic"]], [0.75, 0.25], "rank")
    return inner, outer


def append_neural(classic, neural, frozen, folds):
    def combine(columns, weights):
        if folds is None:
            return blend_predictions(np.column_stack(columns), weights, "logit")
        return fold_blend(columns, weights, "logit", folds)

    return {
        "A": combine([classic["current"], neural], frozen["candidate_A"]["weights"]),
        "B": combine(
            [classic["lightgbm"], classic["value_logistic"], neural],
            frozen["candidate_B"]["weights"],
        ),
        "C": neural,
    }


def write_candidate(root, name, test_ids, prediction, original=None):
    frame = pd.DataFrame({"id": test_ids, "is_fraud": scores(prediction, 299_984)})
    if original is None:
        original = frame.to_csv(index=False).encode()
    path = root / "data/submissions" / f"five_fold_{name}_{sha(original)[:8]}.csv"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(original)
    if file_sha(path) != sha(original):
        raise ValueError(f"Candidate filename collision: {path.name}")
    round_trip = pd.read_csv(path)
    if list(round_trip) != ["id", "is_fraud"]:
        raise ValueError("Invalid candidate columns.")
    validate_prediction_ids(round_trip.id, test_ids)
    np.testing.assert_allclose(round_trip.is_fraud, frame.is_fraud, rtol=0, atol=1e-15)
    return dict(path=str(path.relative_to(root)), sha256=file_sha(path))


def load_five_fold_classical(root, ids, folds, test_ids):
    path = root / ROOT_DIR / "classical_five_fold"
    keys = ("lightgbm", "value_logistic", "xgboost", "risk_logistic")
    signature = sha(
        json.dumps(
            json.loads((path / "configuration.json").read_text()), sort_keys=True
        ).encode()
    )
    with np.load(path / "oof.npz", allow_pickle=False) as archive:
        validate_prediction_ids(archive["ids"], ids)
        np.testing.assert_array_equal(archive["folds"], folds)
        oof = {key: scores(archive[key], len(ids)) for key in keys}
    with np.load(path / "test_predictions.npz", allow_pickle=False) as archive:
        validate_prediction_ids(archive["ids"], test_ids)
        test = {key: scores(archive[key], len(test_ids)) for key in keys}
    for key in keys:
        fold_test = []
        for i in range(5):
            valid = folds == i
            with np.load(
                path / f"fold_{i + 1:02d}_{key}.npz", allow_pickle=False
            ) as saved:
                if saved["signature"].item() != signature:
                    raise ValueError(
                        "Five-fold classical checkpoint configuration mismatch."
                    )
                validate_prediction_ids(saved["val_ids"], ids[valid])
                validate_prediction_ids(saved["test_ids"], test_ids)
                np.testing.assert_array_equal(saved["scores"], oof[key][valid])
                fold_test.append(
                    scores(saved["test_scores"], len(test_ids)).astype(np.float64)
                )
        np.testing.assert_allclose(
            np.mean(fold_test, axis=0), test[key], atol=1e-12, rtol=0
        )
    return oof, test


def score_five_fold(
    root, archive, frozen, ids, labels, folds, test_ids, neural_plan=None
):
    neural, neural_test, verified = verify_cv(
        archive, frozen, ids, labels, folds, test_ids, "reference_five_fold", "control"
    )
    oof, test = load_five_fold_classical(root, ids, folds, test_ids)
    oof["three"], oof["current"] = classical_hierarchy(oof, folds)
    test["three"], test["current"] = classical_hierarchy(test)
    forecasts = append_neural(oof, neural, frozen, folds)
    test_forecasts = append_neural(test, neural_test, frozen, None)
    verification = {"control": verified}
    if neural_plan is not None:
        plan = json.loads(neural_plan.read_text())["selected_neural_blend"]
        if plan is None:
            raise ValueError(
                "No neural ensemble qualified on matched development folds."
            )
        starts, outputs = [], []
        for name in plan["models"]:
            if name == "control":
                starts.append(neural)
                outputs.append(neural_test)
                continue
            extra = archive.parent / f"reference_five_fold_{name}.zip"
            local, final, verification[name] = verify_cv(
                extra, frozen, ids, labels, folds, test_ids, "reference_five_fold", name
            )
            starts.append(local)
            outputs.append(final)
        weights, method = plan["weights"], plan["method"]
        extra_neural = fold_blend(starts, weights, method, folds)
        extra_test = blend_predictions(np.column_stack(outputs), weights, method)
        forecasts.update(
            {
                f"{label}_neural_ensemble": values
                for label, values in append_neural(
                    oof, extra_neural, frozen, folds
                ).items()
            }
        )
        test_forecasts.update(
            {
                f"{label}_neural_ensemble": values
                for label, values in append_neural(
                    test, extra_test, frozen, None
                ).items()
            }
        )

    measured = {
        key: evaluate(labels, folds, pred) for key, pred in {**oof, **forecasts}.items()
    }
    with ZipFile(archive) as zip_file:
        original = zip_file.read("submission.csv")
    candidates = {
        "C": write_candidate(root, "realmlp", test_ids, neural_test, original)
    }

    # All recipes are development-frozen. Apply a fixed consistency gate in
    # full-data five-fold OOF and keep at most one full and one simpler blend.
    promoted = {}
    for name in forecasts:
        if name == "C":
            continue
        delta = np.array(measured[name]["auc_folds"]) - np.array(
            measured["C"]["auc_folds"]
        )
        measured[name]["gain_vs_realmlp_folds"] = delta.tolist()
        if delta.mean() >= 0.0001 and np.all(delta > 0):
            family = "simplified" if name.startswith("B") else "full"
            if (
                family not in promoted
                or measured[name]["auc"] > measured[promoted[family]]["auc"]
            ):
                promoted[family] = name
    for name in promoted.values():
        candidates[name] = write_candidate(
            root, name.lower(), test_ids, test_forecasts[name]
        )
    return dict(
        verification=verification, matched_five_fold=measured, candidates=candidates
    )


def neural_diversity(parts, labels, folds):
    names = list(parts)
    correlations = np.zeros((len(names), len(names)))
    overlap = dict.fromkeys(names[1:])
    for name in overlap:
        overlap[name] = {"common": 0, "control_only": 0, "variant_only": 0}
    for fold in np.unique(folds):
        keep = folds == fold
        values = np.column_stack([parts[name][keep] for name in names])
        ranks = percentile_ranks(values)
        correlations += np.corrcoef(ranks, rowvar=False) / len(np.unique(folds))
        high = (ranks >= 0.99) & labels[keep, None].astype(bool)
        for i, name in enumerate(names[1:], 1):
            overlap[name]["common"] += int(np.sum(high[:, 0] & high[:, i]))
            overlap[name]["control_only"] += int(np.sum(high[:, 0] & ~high[:, i]))
            overlap[name]["variant_only"] += int(np.sum(~high[:, 0] & high[:, i]))
    return dict(
        control_complementarity=overlap,
        mean_spearman=pd.DataFrame(correlations, index=names, columns=names).to_dict(),
    )


def study_matched(root, directory, frozen, ids, labels, folds, test_ids):
    names = ("frequency_precision", "risk", "risk_behavior", "members_32", "six_epochs")
    control = directory / "matched_three_fold_reference_features.zip"
    base, _, check = load_gpu(control, ids, folds, labels, test_ids)
    if (
        not check["fingerprint_matches"]
        or check["archive_sha256"] != frozen["reference_gpu_archive_sha256"]
    ):
        raise ValueError("Original RealMLP control fingerprint changed.")
    runs = {"control": base}
    verified = {"control": check}
    for name in names:
        path = directory / f"matched_three_fold_{name}.zip"
        runs[name], _, verified[name] = verify_cv(
            path, frozen, ids, labels, folds, test_ids, "matched_three_fold", name
        )
    base_row = verified["control"]["auc_folds"]
    blends = []

    def measure(parts, weights, method):
        candidate = fold_blend([runs[name] for name in parts], weights, method, folds)
        result = evaluate(labels, folds, candidate)
        gains = np.array(result["auc_folds"]) - base_row
        row = dict(
            result,
            models=parts,
            weights=weights,
            method=method,
            fold_gains=gains.tolist(),
        )
        if "six_epochs" in parts:
            source = [name for name in parts if name != "six_epochs"]
            limited = np.array(
                [
                    weight
                    for name, weight in zip(parts, weights, strict=True)
                    if name != "six_epochs"
                ]
            )
            kept = fold_blend(
                [runs[name] for name in source], limited / limited.sum(), method, folds
            )
            row["six_epoch_marginal_gains"] = (
                np.array(result["auc_folds"])
                - evaluate(labels, folds, kept)["auc_folds"]
            ).tolist()
        blends.append(row)

    healthy = ["control", *names[:-1]]
    for method in ("probability", "rank", "logit"):
        for omitted in (None, *healthy, "diagnostic"):
            group = [name for name in healthy if name != omitted]
            if omitted == "diagnostic":
                group.append("six_epochs")
            measure(group, [1 / len(group)] * len(group), method)
        for name in names:
            for share in (0.15, 0.35, 0.50):
                measure(["control", name], [1 - share, share], method)
    # Six epochs must also improve the same recipe with its weight removed.
    eligible = [
        row
        for row in blends
        if row["auc"] >= verified["control"]["auc"] + 0.0001
        and min(row["fold_gains"]) > 0
        and (
            "six_epoch_marginal_gains" not in row
            or (
                min(row["six_epoch_marginal_gains"]) > 0
                and np.mean(row["six_epoch_marginal_gains"]) >= 0.0001
            )
        )
    ]
    leader = max(eligible, key=lambda row: row["auc"], default=None)
    candidates = dict(runs)
    if leader is not None:
        candidates["best_neural_blend"] = fold_blend(
            [runs[name] for name in leader["models"]],
            leader["weights"],
            leader["method"],
            folds,
        )
    classical = read_classical(root, ids, folds, labels)
    components = dict(
        current=classical["Current ensemble"],
        lightgbm=classical["LightGBM"],
        value_logistic=classical["Value/digit logistic"],
    )
    combined = {}
    for name, prediction in candidates.items():
        combined[name] = {
            recipe: evaluate(labels, folds, output)
            for recipe, output in append_neural(
                components, prediction, frozen, folds
            ).items()
        }
    return dict(
        verification=verified,
        diversity=neural_diversity(runs, labels, folds),
        neural_blends=blends,
        selected_neural_blend=leader,
        frozen_classical_templates=combined,
    )


def search_classical_templates(root, directory, matched_report, ids, labels, folds):
    """Reweight the two frozen classical architectures on development OOF only."""
    verification = matched_report["verification"]
    standalone = max(verification, key=lambda name: verification[name]["auc"])
    neural_recipe = matched_report["selected_neural_blend"]
    names = ["control", standalone]
    if neural_recipe is not None:
        names.extend(neural_recipe["models"])
    variants = {}
    for name in dict.fromkeys(names):
        file_tag = "reference_features" if name == "control" else name
        archive = directory / f"matched_three_fold_{file_tag}.zip"
        if file_sha(archive) != verification[name]["archive_sha256"]:
            raise ValueError(f"Previously verified archive changed: {archive.name}")
        with ZipFile(archive) as zip_file:
            with np.load(
                io.BytesIO(zip_file.read("oof.npz")), allow_pickle=False
            ) as cached:
                validate_prediction_ids(cached["ids"], ids)
                np.testing.assert_array_equal(cached["folds"], folds)
                variants[name] = scores(cached["scores"], len(ids))
    shortlist = {
        name: variants[name] for name in dict.fromkeys(["control", standalone])
    }
    if neural_recipe is not None:
        shortlist["best_neural_blend"] = fold_blend(
            [variants[name] for name in neural_recipe["models"]],
            neural_recipe["weights"],
            neural_recipe["method"],
            folds,
        )

    classical = read_classical(root, ids, folds, labels)
    baseline = np.array(
        matched_report["frozen_classical_templates"]["control"]["A"]["auc_folds"]
    )
    architectures = {
        "hierarchy": ["Current ensemble"],
        "three_models": ["LightGBM", "Value/digit logistic"],
    }
    trials = []
    for name, neural in shortlist.items():
        for architecture, components in architectures.items():
            columns = [classical[component] for component in components] + [neural]
            for method in ("probability", "rank", "logit"):
                for share in (0.30, 0.40, 0.50, 0.60):
                    weights = [(1 - share) / len(components)] * len(components) + [
                        share
                    ]
                    scores_oof = fold_blend(columns, weights, method, folds)
                    row = evaluate(labels, folds, scores_oof)
                    row.update(
                        architecture=architecture,
                        models=[*components, name],
                        method=method,
                        weights=weights,
                        gain_vs_frozen_a=float(
                            (np.array(row["auc_folds"]) - baseline).mean()
                        ),
                        fold_gains_vs_frozen_a=(
                            np.array(row["auc_folds"]) - baseline
                        ).tolist(),
                    )
                    trials.append(row)
    # The shortlist uses all development folds. This checks weight sensitivity
    # conditional on that shortlist, without consulting the reserved labels.
    selected = {}
    for architecture in architectures:
        group = [row for row in trials if row["architecture"] == architecture]
        sensitivity = []
        for fold in sorted(set(folds)):
            other = np.arange(len(baseline)) != fold
            best = max(
                group, key=lambda row: np.mean(np.array(row["auc_folds"])[other])
            )
            sensitivity.append(
                dict(
                    fold=int(fold) + 1,
                    models=best["models"],
                    weights=best["weights"],
                    method=best["method"],
                    auc=best["auc_folds"][fold],
                    gain_vs_frozen_a=float(best["auc_folds"][fold] - baseline[fold]),
                )
            )
        selected[architecture] = dict(
            best=max(group, key=lambda row: row["auc"]), weight_sensitivity=sensitivity
        )
    return dict(
        matched_only=True,
        shortlist=list(shortlist),
        trials=trials,
        architectures=selected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Run ZIP, or directory of ZIPs for matched studies"
    )
    parser.add_argument(
        "--protocol",
        choices=(
            "frozen_reserved",
            "matched_three_fold",
            "reference_five_fold",
            "matched_study",
            "matched_classical_search",
            "five_fold_comparison",
        ),
        required=True,
    )
    parser.add_argument(
        "--preset", choices=NEW_PRESETS.keys() | FINAL_PRESETS.keys(), default="control"
    )
    parser.add_argument(
        "--neural-plan",
        type=Path,
        help="Verified matched-study JSON for the classical search or an optional frozen five-fold neural recipe",
    )
    args = parser.parse_args()
    root = Path.cwd()
    frozen = load_frozen(root)
    ids, folds, labels, test_ids = read_inputs(root)
    if args.protocol == "frozen_reserved":
        report = verify_reserved(root, args.archive, frozen, test_ids)
    elif args.protocol == "matched_study":
        report = study_matched(root, args.archive, frozen, ids, labels, folds, test_ids)
    elif args.protocol == "matched_classical_search":
        if args.neural_plan is None:
            parser.error(
                "matched_classical_search requires --neural-plan with the verified matched-study JSON"
            )
        report = search_classical_templates(
            root,
            args.archive,
            json.loads(args.neural_plan.read_text()),
            ids,
            labels,
            folds,
        )
    elif args.protocol == "five_fold_comparison":
        ids, labels, folds = five_fold_inputs(root)
        report = score_five_fold(
            root, args.archive, frozen, ids, labels, folds, test_ids, args.neural_plan
        )
    else:
        if args.protocol == "reference_five_fold":
            ids, labels, folds = five_fold_inputs(root)
        _, _, report = verify_cv(
            args.archive,
            frozen,
            ids,
            labels,
            folds,
            test_ids,
            args.protocol,
            args.preset,
        )
    print(json.dumps(report, indent=2))
