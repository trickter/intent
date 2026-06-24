from __future__ import annotations

from intent_classifier.baseline import BaselinePredictor, train_baseline
from intent_classifier.config import load_intent_config
from intent_classifier.data import load_jsonl, split_records


def test_baseline_trains_and_predicts(tmp_path) -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    split = split_records(records, config, seed=42)
    report = train_baseline(
        split["train"],
        split["validation"],
        split["test"],
        config,
        tmp_path,
    )
    predictor = BaselinePredictor(tmp_path)
    probabilities = predictor.probabilities(["上海明天会下雨吗"])
    assert 0.0 <= report["validation"]["macro_f1"] <= 1.0
    assert probabilities.shape == (1, len(config.labels))

