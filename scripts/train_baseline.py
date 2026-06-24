from __future__ import annotations

import argparse
import json
from pathlib import Path

from intent_classifier.baseline import train_baseline
from intent_classifier.config import load_intent_config, read_yaml
from intent_classifier.data import assert_no_split_leakage, load_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the TF-IDF intent baseline.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--intents", default="configs/intents.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--output", default="outputs/baseline")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    split = {
        name: load_jsonl(data_dir / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    assert_no_split_leakage(split)
    config = load_intent_config(args.intents)
    training = read_yaml(args.train_config)
    report = train_baseline(
        split["train"],
        split["validation"],
        split["test"],
        config,
        args.output,
        seed=int(training["training"]["seed"]),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

