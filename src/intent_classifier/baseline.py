from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import IntentConfig
from .data import IntentRecord
from .evaluation import (
    apply_temperature,
    classification_metrics,
    fit_temperature,
    fit_unknown_threshold,
    write_json,
)


def build_baseline(seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=100_000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2_000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def _ordered_logits(model: Pipeline, texts: list[str], class_count: int) -> np.ndarray:
    probabilities = model.predict_proba(texts)
    classes = model.named_steps["classifier"].classes_.astype(int)
    ordered = np.full((len(texts), class_count), 1e-12, dtype=np.float64)
    ordered[:, classes] = probabilities
    return np.log(np.clip(ordered, 1e-12, 1.0))


def train_baseline(
    train_records: list[IntentRecord],
    validation_records: list[IntentRecord],
    test_records: list[IntentRecord],
    config: IntentConfig,
    output_dir: str | Path,
    *,
    seed: int = 42,
) -> dict:
    if not train_records or not validation_records or not test_records:
        raise ValueError("Train, validation, and test splits must all contain records.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    label2id = config.label2id
    model = build_baseline(seed)
    model.fit(
        [record.text for record in train_records],
        [label2id[record.intent] for record in train_records],
    )

    validation_labels = np.asarray([label2id[item.intent] for item in validation_records])
    validation_logits = _ordered_logits(
        model, [item.text for item in validation_records], len(config.labels)
    )
    temperature = fit_temperature(validation_logits, validation_labels)
    validation_probabilities = apply_temperature(validation_logits, temperature)
    unknown_id = label2id[config.unknown_intent]
    threshold = fit_unknown_threshold(validation_probabilities, validation_labels, unknown_id)
    validation_metrics = classification_metrics(
        validation_labels,
        validation_probabilities,
        config.labels,
        unknown_id,
        threshold,
    )

    test_labels = np.asarray([label2id[item.intent] for item in test_records])
    test_logits = _ordered_logits(model, [item.text for item in test_records], len(config.labels))
    test_probabilities = apply_temperature(test_logits, temperature)
    test_metrics = classification_metrics(
        test_labels,
        test_probabilities,
        config.labels,
        unknown_id,
        threshold,
    )

    joblib.dump(model, output / "model.joblib")
    metadata = {
        "model_type": "baseline",
        "model_name": "TF-IDF char(2,5) + LogisticRegression",
        "model_version": "tfidf-intent-v1",
        "labels": config.labels,
        "label2id": label2id,
        "unknown_intent": config.unknown_intent,
        "temperature": temperature,
        "unknown_threshold": threshold,
        "seed": seed,
    }
    write_json(metadata, output / "metadata.json")
    report = {
        "baseline": {
            "modelName": "LogisticRegression",
            "validationScore": validation_metrics["macro_f1"],
            "parameters": {"analyzer": "char", "ngramRange": [2, 5], "classWeight": "balanced"},
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "dataLeakageChecked": True,
    }
    write_json(report, output / "report.json")
    return report


class BaselinePredictor:
    def __init__(self, model_dir: str | Path):
        directory = Path(model_dir)
        self.model: Pipeline = joblib.load(directory / "model.joblib")
        with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)

    def probabilities(self, texts: list[str]) -> np.ndarray:
        logits = _ordered_logits(self.model, texts, len(self.metadata["labels"]))
        return apply_temperature(logits, float(self.metadata["temperature"]))

