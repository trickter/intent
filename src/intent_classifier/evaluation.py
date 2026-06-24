from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / max(temperature, 1e-6))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.linspace(0.5, 3.0, 101)
    best_temperature = 1.0
    best_loss = math.inf
    for temperature in candidates:
        probabilities = apply_temperature(logits, float(temperature))
        candidate_loss = log_loss(labels, probabilities, labels=np.arange(logits.shape[1]))
        if candidate_loss < best_loss:
            best_loss = candidate_loss
            best_temperature = float(temperature)
    return best_temperature


def apply_unknown_threshold(
    probabilities: np.ndarray, unknown_id: int, threshold: float
) -> np.ndarray:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    return np.where(confidence < threshold, unknown_id, predictions)


def fit_unknown_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    unknown_id: int,
) -> float:
    best_threshold = 0.0
    best_score = -1.0
    for threshold in np.linspace(0.0, 0.9, 91):
        predictions = apply_unknown_threshold(probabilities, unknown_id, float(threshold))
        score = f1_score(labels, predictions, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def classification_metrics(
    labels: Sequence[int],
    probabilities: np.ndarray,
    label_names: list[str],
    unknown_id: int,
    threshold: float,
) -> dict:
    labels_array = np.asarray(labels)
    predictions = apply_unknown_threshold(probabilities, unknown_id, threshold)
    report = classification_report(
        labels_array,
        predictions,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels_array, predictions)),
        "macro_f1": float(f1_score(labels_array, predictions, average="macro", zero_division=0)),
        "unknown_threshold": threshold,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            labels_array, predictions, labels=list(range(len(label_names)))
        ).tolist(),
        "label_order": label_names,
    }


def benchmark_latency(
    predict_one: Callable[[str], object],
    texts: Sequence[str],
    *,
    warmup: int = 3,
    repeats: int = 20,
) -> dict:
    if not texts:
        return {"samples": 0, "p50_seconds": None, "p95_seconds": None}
    for index in range(warmup):
        predict_one(texts[index % len(texts)])
    durations: list[float] = []
    for index in range(repeats):
        start = time.perf_counter()
        predict_one(texts[index % len(texts)])
        durations.append(time.perf_counter() - start)
    return {
        "samples": repeats,
        "p50_seconds": float(np.percentile(durations, 50)),
        "p95_seconds": float(np.percentile(durations, 95)),
    }


def write_json(data: dict, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)

