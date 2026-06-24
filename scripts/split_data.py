from __future__ import annotations

import argparse
import json

from intent_classifier.config import load_intent_config, read_yaml
from intent_classifier.data import (
    load_jsonl,
    save_split,
    split_records,
    validate_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leakage-safe dataset splits.")
    parser.add_argument("--data", default="data/raw/intents.jsonl")
    parser.add_argument("--intents", default="configs/intents.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()

    intents = load_intent_config(args.intents)
    training = read_yaml(args.train_config)
    records = load_jsonl(args.data)
    validation = validate_records(
        records,
        intents,
        production=args.production,
        production_minimum=training.get("production_data_minimum"),
    )
    if not validation.valid:
        print(json.dumps(validation.__dict__, ensure_ascii=False, indent=2))
        return 1

    split_config = training["split"]
    seed = int(training["training"]["seed"])
    split = split_records(
        records,
        intents,
        validation_ratio=float(split_config["validation_ratio"]),
        test_ratio=float(split_config["test_ratio"]),
        seed=seed,
    )
    manifest = save_split(
        split,
        args.output,
        dataset_sha256=validation.dataset_sha256,
        seed=seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

