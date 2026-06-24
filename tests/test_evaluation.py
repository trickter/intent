from __future__ import annotations

import numpy as np

from intent_classifier.evaluation import (
    apply_temperature,
    apply_unknown_threshold,
    fit_temperature,
    fit_unknown_threshold,
)
from intent_classifier.predictor import prediction_from_probabilities


def test_temperature_and_threshold_are_bounded() -> None:
    logits = np.asarray([[5.0, 0.0], [0.2, 0.3], [0.0, 4.0]])
    labels = np.asarray([0, 1, 1])
    temperature = fit_temperature(logits, labels)
    probabilities = apply_temperature(logits, temperature)
    threshold = fit_unknown_threshold(probabilities, labels, unknown_id=1)
    predictions = apply_unknown_threshold(probabilities, unknown_id=1, threshold=threshold)
    assert 0.5 <= temperature <= 3.0
    assert 0.0 <= threshold <= 0.9
    assert predictions.shape == labels.shape


def test_prediction_contract_applies_unknown_threshold() -> None:
    metadata = {
        "labels": ["search_web", "unknown"],
        "unknown_intent": "unknown",
        "unknown_threshold": 0.8,
        "model_version": "test-v1",
    }
    result = prediction_from_probabilities(
        np.asarray([[0.6, 0.4]]), metadata, top_k=2
    )
    assert result["intent"] == "unknown"
    assert result["is_unknown"] is True
    assert len(result["top_k"]) == 2

