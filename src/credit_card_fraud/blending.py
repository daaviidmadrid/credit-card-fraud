"""Small, label-free helpers for aligned fraud prediction blends."""

import numpy as np
import pandas as pd


def validate_prediction_ids(actual: np.ndarray, expected: np.ndarray) -> None:
    """Reject missing, duplicate, or reordered transaction IDs."""
    left, right = pd.Index(actual), pd.Index(expected)
    if left.hasnans or right.hasnans or not left.is_unique or not right.is_unique:
        raise ValueError("Prediction IDs must be present and unique.")
    if not np.array_equal(left.to_numpy(), right.to_numpy()):
        raise ValueError("Prediction IDs must match the expected order exactly.")


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    """Return average-tie midpoint ranks, independently for each score column."""
    values = np.asarray(scores, dtype=float)
    if values.ndim not in (1, 2) or values.size == 0:
        raise ValueError("Scores must be a nonempty vector or matrix.")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite.")
    ranks = pd.DataFrame(values).rank(method="average").to_numpy()
    result = (ranks - 0.5) / len(values)
    return result[:, 0] if values.ndim == 1 else result


def blend_predictions(
    predictions: np.ndarray, weights: np.ndarray, method: str = "probability"
) -> np.ndarray:
    """Blend aligned probability columns without fitting on evaluation labels."""
    values = np.asarray(predictions, dtype=float)
    coefficients = np.asarray(weights, dtype=float)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Predictions must be a nonempty rows-by-models matrix.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Prediction probabilities must be finite and in [0, 1].")
    if coefficients.ndim != 1 or len(coefficients) != values.shape[1]:
        raise ValueError("Provide one weight for each prediction column.")
    if not np.isfinite(coefficients).all() or (coefficients < 0).any():
        raise ValueError("Weights must be finite and nonnegative.")
    if not np.isclose(coefficients.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Weights must sum to one.")
    if method == "probability":
        return np.clip(values @ coefficients, 0, 1)
    if method == "rank":
        return percentile_ranks(values) @ coefficients
    if method == "logit":
        bounded = np.clip(values, 1e-6, 1 - 1e-6)
        logits = np.log(bounded) - np.log1p(-bounded)
        return np.exp(-np.logaddexp(0, -(logits @ coefficients)))
    raise ValueError("Method must be probability, rank, or logit.")
