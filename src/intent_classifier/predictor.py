from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .baseline import BaselinePredictor
from .qwen import QwenPredictorBackend


def prediction_from_probabilities(
    probabilities: np.ndarray,
    metadata: dict[str, Any],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    labels = metadata["labels"]
    unknown_intent = metadata["unknown_intent"]
    threshold = float(metadata["unknown_threshold"])
    scores = probabilities[0]
    best_id = int(scores.argmax())
    confidence = float(scores[best_id])
    intent = labels[best_id] if confidence >= threshold else unknown_intent
    ranked = np.argsort(scores)[::-1][: max(1, min(top_k, len(labels)))]
    return {
        "intent": intent,
        "confidence": confidence,
        "is_unknown": intent == unknown_intent,
        "top_k": [
            {"intent": labels[int(index)], "score": float(scores[int(index)])}
            for index in ranked
        ],
        "model_version": metadata["model_version"],
    }


class IntentPredictor:
    """Unified predictor for either the baseline or Qwen model directory."""

    def __init__(self, model_dir: str | Path, device: str = "auto"):
        directory = Path(model_dir)
        with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata["model_type"] == "baseline":
            self.backend = BaselinePredictor(directory)
        elif metadata["model_type"].startswith("qwen_"):
            self.backend = QwenPredictorBackend(directory, device_name=device)
        else:
            raise ValueError(f"Unknown model type: {metadata['model_type']}")
        self.metadata = self.backend.metadata

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        probabilities = self.backend.probabilities([text])
        return prediction_from_probabilities(probabilities, self.metadata, top_k=top_k)

