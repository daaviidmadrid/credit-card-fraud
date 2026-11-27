"""Deterministic examples for ranking, blend arithmetic, and ID integrity."""

import numpy as np
import pytest

from credit_card_fraud.blending import (
    blend_predictions,
    percentile_ranks,
    validate_prediction_ids,
)


def test_average_ties_and_columnwise_percentiles():
    scores = np.array([0.1, 0.1, 0.8, 0.5])
    expected = [0.25, 0.25, 0.875, 0.625]
    np.testing.assert_array_equal(percentile_ranks(scores), expected)
    np.testing.assert_array_equal(
        percentile_ranks(np.column_stack([scores, scores * 10]))[:, 1], expected
    )


def test_probability_and_logit_arithmetic():
    predictions = np.array([[0.1, 0.8], [0.7, 0.3]])
    weights = np.array([0.8, 0.2])
    np.testing.assert_allclose(blend_predictions(predictions, weights), [0.24, 0.62])
    logits = np.log(predictions / (1 - predictions))
    expected = 1 / (1 + np.exp(-(logits @ weights)))
    np.testing.assert_allclose(
        blend_predictions(predictions, weights, "logit"), expected
    )


def test_rank_blend_ignores_monotone_component_rescaling():
    predictions = np.array([[0.1, 0.9], [0.2, 0.3], [0.8, 0.7]])
    transformed = predictions.copy()
    transformed[:, 0] **= 2
    expected = [0.5, 1 / 3, 2 / 3]
    np.testing.assert_allclose(
        blend_predictions(predictions, [0.5, 0.5], "rank"), expected
    )
    np.testing.assert_array_equal(
        blend_predictions(predictions, [0.5, 0.5], "rank"),
        blend_predictions(transformed, [0.5, 0.5], "rank"),
    )


def test_logit_extremes_remain_finite():
    result = blend_predictions([[0, 1], [1, 0]], [0.5, 0.5], "logit")
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, [0.5, 0.5], atol=1e-10)


@pytest.mark.parametrize("scores", [[], [np.nan], [np.inf], np.zeros((1, 1, 1))])
def test_invalid_rank_inputs(scores):
    with pytest.raises(ValueError):
        percentile_ranks(scores)


@pytest.mark.parametrize(
    ("predictions", "weights", "method"),
    [
        ([], [1], "probability"),
        ([[np.nan, 0.2]], [0.5, 0.5], "probability"),
        ([[1.1, 0.2]], [0.5, 0.5], "rank"),
        ([[0.1, 0.2]], [-0.1, 1.1], "probability"),
        ([[0.1, 0.2]], [0.2, 0.2], "probability"),
        ([[0.1, 0.2]], [1], "probability"),
        ([[0.1, 0.2]], [np.nan, 0.2], "logit"),
        ([[0.1, 0.2]], [0.5, 0.5], "unsupported"),
    ],
)
def test_invalid_blends(predictions, weights, method):
    with pytest.raises(ValueError):
        blend_predictions(predictions, weights, method)


@pytest.mark.parametrize("actual", [[2, 1, 3], [1, 1, 3], [1, np.nan, 3], [1, 2]])
def test_reordered_or_invalid_ids_are_rejected(actual):
    with pytest.raises(ValueError):
        validate_prediction_ids(np.array(actual), np.array([1, 2, 3]))


def test_exact_id_alignment():
    validate_prediction_ids(np.array([101, 8, 44]), np.array([101, 8, 44]))
