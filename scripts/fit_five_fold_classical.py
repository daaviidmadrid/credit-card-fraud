"""Fit the four frozen classical components on the RealMLP five-fold schedule."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import nbformat
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from credit_card_fraud.blending import validate_prediction_ids

MODELS = {
    "lightgbm": "Current LightGBM",
    "value_logistic": "Value/digit logistic",
    "xgboost": "XGBoost raw control",
    "risk_logistic": "Logistic all signals",
}


def model_definitions(root):
    """Load the verified input cell and shared fit functions from the project notebook."""
    path = root / "notebooks/02_model_experiments.ipynb"
    notebook = nbformat.read(path, 4)
    prefixes = (
        "import hashlib\n",
        "FLAGS = [",
        "CONFIGURATIONS = {",
        "def clean_indicator(",
        "def value_features(",
        "from scipy.special import expit",
        "SIGNAL_CONFIGS = {",
    )
    sources = []
    for prefix in prefixes:
        (cell,) = (
            c.source
            for c in notebook.cells
            if c.cell_type == "code" and c.source.startswith(prefix)
        )
        sources.append(cell)
    # Omit the interactive data summary when running these definitions from the CLI.
    sources[0] = sources[0].split("\ndisplay(", 1)[0]
    definitions = {}
    for source in sources:
        exec(compile(source, str(path), "exec"), definitions)
    digest = hashlib.sha256("\n".join(sources).encode()).hexdigest()
    return definitions, digest


def valid_scores(predictions, length):
    if (
        predictions.shape != (length,)
        or not np.isfinite(predictions).all()
        or not ((0 <= predictions) & (predictions <= 1)).all()
    ):
        raise ValueError("Invalid cached or computed prediction vector.")


def fit_all(root):
    definition, code_digest = model_definitions(root)
    X, y, X_test = (definition[name] for name in ("X", "y", "X_test"))
    configurations = definition["CONFIGURATIONS"]
    ids = definition["train"].id.to_numpy()
    test_ids = definition["test"].id.to_numpy()
    config = dict(
        code_sha256=code_digest,
        train_sha256=definition["data_sha"],
        test_sha256=definition["expected_hashes"]["test.csv"],
        versions=definition["versions"],
        folds=5,
        fold_seed=42,
        models=MODELS,
    )
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output = root / "data/experiments/neural_integration/classical_five_fold"
    output.mkdir(parents=True, exist_ok=True)
    configuration_file = output / "configuration.json"
    if (
        configuration_file.exists()
        and json.loads(configuration_file.read_text()) != config
    ):
        raise ValueError(
            "Five-fold classical cache belongs to a different configuration."
        )
    configuration_file.write_text(json.dumps(config, indent=2) + "\n")

    folds = np.full(len(ids), -1, dtype=np.int8)
    oof = {name: np.empty(len(ids)) for name in MODELS}
    test = {name: [] for name in MODELS}
    for fold, (fit, val) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
    ):
        folds[val] = fold
        for key, model in MODELS.items():
            checkpoint = output / f"fold_{fold + 1:02d}_{key}.npz"
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    if saved["signature"].item() != signature:
                        raise ValueError(
                            f"Configuration mismatch for {checkpoint.name}"
                        )
                    validate_prediction_ids(saved["val_ids"], ids[val])
                    validate_prediction_ids(saved["test_ids"], test_ids)
                    scores, test_scores = saved["scores"], saved["test_scores"]
                print(f"Fold {fold + 1}/5, {key}: resumed", flush=True)
            else:
                print(
                    f"Fold {fold + 1}/5, {key}: fitting on {len(fit):,} rows",
                    flush=True,
                )
                started = perf_counter()
                with threadpool_limits(limits=1, user_api="blas"):
                    if key == "risk_logistic":
                        fitted = definition["fit_signal_model"](
                            model, X.iloc[fit], y.iloc[fit], 42
                        )
                        predict = definition["predict_signal_model"]
                    else:
                        spec = configurations[model]
                        seed = fold + 1 if spec.get("fold_seeds") else 42
                        fitted = definition["fit_for_evaluation"](
                            spec, X.iloc[fit], y.iloc[fit], seed
                        )
                        predict = definition["predict_for_evaluation"]
                    scores = np.asarray(predict(fitted, X.iloc[val]))
                    test_scores = np.asarray(predict(fitted, X_test))
                valid_scores(scores, len(val))
                valid_scores(test_scores, len(test_ids))
                with checkpoint.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        signature=signature,
                        val_ids=ids[val],
                        test_ids=test_ids,
                        scores=scores,
                        test_scores=test_scores,
                    )
                checkpoint.with_suffix(".tmp").replace(checkpoint)
                print(
                    f"Fold {fold + 1}/5, {key}: exported in {perf_counter() - started:.1f}s",
                    flush=True,
                )
            valid_scores(scores, len(val))
            valid_scores(test_scores, len(test_ids))
            oof[key][val] = scores
            test[key].append(test_scores.astype(np.float64))

    assert (folds >= 0).all()
    np.savez_compressed(output / "oof.npz", ids=ids, folds=folds, **oof)
    np.savez_compressed(
        output / "test_predictions.npz",
        ids=test_ids,
        **{key: np.mean(parts, axis=0) for key, parts in test.items()},
    )
    print(f"Five-fold classical predictions: {output}", flush=True)


if __name__ == "__main__":
    fit_all(Path.cwd())
