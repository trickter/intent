from __future__ import annotations

import argparse
import json

from intent_classifier.config import load_intent_config, read_yaml
from intent_classifier.data import load_jsonl, validate_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the raw intent dataset.")
    parser.add_argument("--data", default="data/raw/intents.jsonl")
    parser.add_argument("--intents", default="configs/intents.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()

    intents = load_intent_config(args.intents)
    training = read_yaml(args.train_config)
    report = validate_records(
        load_jsonl(args.data),
        intents,
        production=args.production,
        production_minimum=training.get("production_data_minimum"),
    )
    print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())

