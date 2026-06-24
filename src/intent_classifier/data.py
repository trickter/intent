from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .config import IntentConfig

REQUIRED_FIELDS = {"id", "text", "intent", "group_id", "source", "language"}
ALLOWED_SOURCES = {"human", "synthetic", "production"}


@dataclass(frozen=True)
class IntentRecord:
    id: str
    text: str
    intent: str
    group_id: str
    source: str
    language: str


@dataclass
class ValidationReport:
    valid: bool
    record_count: int
    intent_counts: dict[str, int]
    source_counts: dict[str, int]
    errors: list[str]
    warnings: list[str]
    dataset_sha256: str
    data_leakage_checked: bool = False


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def load_jsonl(path: str | Path) -> list[IntentRecord]:
    records: list[IntentRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{path}:{line_number}: each line must be a JSON object.")
            missing = REQUIRED_FIELDS - raw.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields {sorted(missing)}")
            records.append(
                IntentRecord(
                    id=str(raw["id"]),
                    text=str(raw["text"]),
                    intent=str(raw["intent"]),
                    group_id=str(raw["group_id"]),
                    source=str(raw["source"]),
                    language=str(raw["language"]),
                )
            )
    return records


def write_jsonl(records: Iterable[IntentRecord], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def dataset_hash(records: Sequence[IntentRecord]) -> str:
    canonical = "\n".join(
        json.dumps(asdict(record), ensure_ascii=False, sort_keys=True)
        for record in sorted(records, key=lambda item: item.id)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_records(
    records: Sequence[IntentRecord],
    config: IntentConfig,
    *,
    production: bool = False,
    production_minimum: dict | None = None,
) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    ids: set[str] = set()
    text_to_intents: dict[str, set[str]] = defaultdict(set)
    group_to_intents: dict[str, set[str]] = defaultdict(set)

    for index, record in enumerate(records, start=1):
        prefix = f"record {index} ({record.id or 'missing-id'})"
        if not record.id.strip():
            errors.append(f"{prefix}: id is empty")
        elif record.id in ids:
            errors.append(f"{prefix}: duplicate id")
        ids.add(record.id)

        if not record.text.strip():
            errors.append(f"{prefix}: text is empty")
        if not record.group_id.strip():
            errors.append(f"{prefix}: group_id is empty")
        if record.intent not in config.intents:
            errors.append(f"{prefix}: undefined intent '{record.intent}'")
        if record.source not in ALLOWED_SOURCES:
            errors.append(f"{prefix}: invalid source '{record.source}'")
        if record.language != config.language:
            warnings.append(
                f"{prefix}: language '{record.language}' differs from configured '{config.language}'"
            )

        text_to_intents[normalize_text(record.text)].add(record.intent)
        group_to_intents[record.group_id].add(record.intent)

    for text, intents in text_to_intents.items():
        if len(intents) > 1:
            errors.append(
                f"same normalized text has conflicting intents {sorted(intents)}: {text[:80]}"
            )
    for group_id, intents in group_to_intents.items():
        if len(intents) > 1:
            errors.append(f"group_id '{group_id}' spans multiple intents: {sorted(intents)}")

    intent_counts = Counter(record.intent for record in records)
    missing_labels = set(config.labels) - intent_counts.keys()
    if missing_labels:
        errors.append(f"dataset is missing labels: {sorted(missing_labels)}")

    if production:
        minimum = production_minimum or {}
        train_min = int(minimum.get("train_per_known_intent", 120))
        eval_min = int(minimum.get("validation_per_intent", 30)) + int(
            minimum.get("test_per_intent", 30)
        )
        required_total = train_min + eval_min
        for label in config.labels:
            required = required_total if label != config.unknown_intent else eval_min
            if intent_counts[label] < required:
                errors.append(
                    f"production data for '{label}' has {intent_counts[label]} records; "
                    f"at least {required} are required before splitting"
                )

        if records:
            unknown_fraction = intent_counts[config.unknown_intent] / len(records)
            lower = float(minimum.get("unknown_fraction_min", 0.15))
            upper = float(minimum.get("unknown_fraction_max", 0.20))
            if not lower <= unknown_fraction <= upper:
                errors.append(
                    f"unknown fraction is {unknown_fraction:.1%}; expected {lower:.0%}-{upper:.0%}"
                )
    else:
        warnings.append(
            "Demo validation mode is active. Use --production before treating metrics as acceptance results."
        )

    return ValidationReport(
        valid=not errors,
        record_count=len(records),
        intent_counts=dict(sorted(intent_counts.items())),
        source_counts=dict(sorted(Counter(record.source for record in records).items())),
        errors=errors,
        warnings=warnings,
        dataset_sha256=dataset_hash(records),
    )


def _allocate_group_counts(group_count: int, validation_ratio: float, test_ratio: float) -> tuple[int, int]:
    if group_count < 3:
        return 0, 0
    test_count = max(1, round(group_count * test_ratio))
    validation_count = max(1, round(group_count * validation_ratio))
    while group_count - test_count - validation_count < 1:
        if test_count >= validation_count and test_count > 1:
            test_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            break
    return validation_count, test_count


def split_records(
    records: Sequence[IntentRecord],
    config: IntentConfig,
    *,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[IntentRecord]]:
    if validation_ratio <= 0 or test_ratio <= 0 or validation_ratio + test_ratio >= 1:
        raise ValueError("validation_ratio and test_ratio must be positive and sum to less than 1.")

    grouped: dict[str, dict[str, list[IntentRecord]]] = defaultdict(lambda: defaultdict(list))
    synthetic: list[IntentRecord] = []
    for record in records:
        if record.source == "synthetic":
            synthetic.append(record)
        else:
            grouped[record.intent][record.group_id].append(record)

    split: dict[str, list[IntentRecord]] = {"train": [], "validation": [], "test": []}
    rng = random.Random(seed)

    for label in config.labels:
        groups = list(grouped[label].items())
        rng.shuffle(groups)
        validation_count, test_count = _allocate_group_counts(
            len(groups), validation_ratio, test_ratio
        )
        test_groups = groups[:test_count]
        validation_groups = groups[test_count : test_count + validation_count]
        train_groups = groups[test_count + validation_count :]
        for name, selected in (
            ("train", train_groups),
            ("validation", validation_groups),
            ("test", test_groups),
        ):
            split[name].extend(record for _, group_records in selected for record in group_records)

    split["train"].extend(synthetic)
    for name in split:
        rng.shuffle(split[name])
    assert_no_split_leakage(split)
    return split


def assert_no_split_leakage(split: dict[str, Sequence[IntentRecord]]) -> None:
    group_locations: dict[str, set[str]] = defaultdict(set)
    text_locations: dict[str, set[str]] = defaultdict(set)
    for split_name, records in split.items():
        for record in records:
            group_locations[record.group_id].add(split_name)
            text_locations[normalize_text(record.text)].add(split_name)

    group_leaks = {key: value for key, value in group_locations.items() if len(value) > 1}
    text_leaks = {key: value for key, value in text_locations.items() if len(value) > 1}
    if group_leaks or text_leaks:
        raise ValueError(
            "Data leakage detected. "
            f"group_id overlaps={list(group_leaks)[:5]}, text overlaps={list(text_leaks)[:5]}"
        )


def save_split(
    split: dict[str, list[IntentRecord]],
    output_dir: str | Path,
    *,
    dataset_sha256: str,
    seed: int,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in split.items():
        write_jsonl(records, output / f"{name}.jsonl")

    manifest = {
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "counts": {
            name: {
                "total": len(records),
                "by_intent": dict(sorted(Counter(item.intent for item in records).items())),
                "by_source": dict(sorted(Counter(item.source for item in records).items())),
            }
            for name, records in split.items()
        },
        "data_leakage_checked": True,
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest
