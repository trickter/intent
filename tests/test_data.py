from __future__ import annotations

from dataclasses import replace

import pytest

from intent_classifier.config import load_intent_config
from intent_classifier.data import (
    IntentRecord,
    assert_no_split_leakage,
    load_jsonl,
    split_records,
    validate_records,
)


def test_demo_dataset_is_structurally_valid() -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    report = validate_records(records, config)
    assert report.valid
    assert set(report.intent_counts) == set(config.labels)


def test_group_split_has_no_leakage() -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    split = split_records(records, config, seed=42)
    assert_no_split_leakage(split)
    assert split["train"]
    assert split["validation"]
    assert split["test"]


def test_synthetic_records_only_enter_train() -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    synthetic = replace(
        records[0],
        id="synthetic_001",
        text="帮我在网上找一下最新科技资讯",
        group_id="synthetic_search_001",
        source="synthetic",
    )
    split = split_records([*records, synthetic], config, seed=42)
    assert synthetic in split["train"]
    assert synthetic not in split["validation"]
    assert synthetic not in split["test"]


def test_conflicting_duplicate_text_is_rejected() -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    conflicting = IntentRecord(
        id="conflict_001",
        text=records[0].text,
        intent="unknown",
        group_id="conflict_group",
        source="human",
        language="zh-CN",
    )
    report = validate_records([*records, conflicting], config)
    assert not report.valid
    assert any("conflicting intents" in error for error in report.errors)


def test_production_gate_rejects_demo_volume() -> None:
    config = load_intent_config("configs/intents.yaml")
    records = load_jsonl("data/raw/intents.jsonl")
    report = validate_records(records, config, production=True)
    assert not report.valid
    assert any("production data" in error for error in report.errors)

