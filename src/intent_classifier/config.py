from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class IntentDefinition:
    name: str
    description: str
    api: str
    confused_with: tuple[str, ...]


@dataclass(frozen=True)
class IntentConfig:
    version: int
    language: str
    unknown_intent: str
    intents: dict[str, IntentDefinition]

    @property
    def labels(self) -> list[str]:
        return list(self.intents)

    @property
    def label2id(self) -> dict[str, int]:
        return {label: index for index, label in enumerate(self.labels)}

    @property
    def id2label(self) -> dict[int, str]:
        return {index: label for label, index in self.label2id.items()}


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML object.")
    return data


def load_intent_config(path: str | Path = "configs/intents.yaml") -> IntentConfig:
    data = read_yaml(path)
    raw_intents = data.get("intents")
    if not isinstance(raw_intents, dict) or not raw_intents:
        raise ValueError("intents.yaml must contain a non-empty 'intents' mapping.")

    intents: dict[str, IntentDefinition] = {}
    for name, raw in raw_intents.items():
        if not isinstance(raw, dict):
            raise ValueError(f"Intent '{name}' must be an object.")
        intents[name] = IntentDefinition(
            name=name,
            description=str(raw.get("description", "")).strip(),
            api=str(raw.get("api", "")).strip(),
            confused_with=tuple(raw.get("confused_with", [])),
        )

    unknown_intent = str(data.get("unknown_intent", "unknown"))
    if unknown_intent not in intents:
        raise ValueError(f"Unknown intent '{unknown_intent}' is not defined.")

    undefined_confusions = {
        confused
        for intent in intents.values()
        for confused in intent.confused_with
        if confused not in intents
    }
    if undefined_confusions:
        raise ValueError(f"Undefined confused_with labels: {sorted(undefined_confusions)}")

    return IntentConfig(
        version=int(data.get("version", 1)),
        language=str(data.get("language", "zh-CN")),
        unknown_intent=unknown_intent,
        intents=intents,
    )

