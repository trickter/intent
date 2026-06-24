from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from intent_classifier.config import load_intent_config, read_yaml
from intent_classifier.data import assert_no_split_leakage, load_jsonl
from intent_classifier.qwen import train_qwen, training_config_from_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Qwen classification head or LoRA adapter.")
    parser.add_argument("--mode", choices=["head", "lora"], default="lora")
    parser.add_argument("--device", default="auto", help="auto, xpu, cuda, or cpu")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--intents", default="configs/intents.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow network access instead of requiring scripts/download_model.py first.",
    )
    args = parser.parse_args()
    if args.allow_download:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    data_dir = Path(args.data_dir)
    split = {
        name: load_jsonl(data_dir / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    assert_no_split_leakage(split)
    intents = load_intent_config(args.intents)
    raw_training = read_yaml(args.train_config)
    training = training_config_from_yaml(raw_training)
    output = args.output or f"outputs/qwen-{args.mode}"
    report = train_qwen(
        split["train"],
        split["validation"],
        split["test"],
        intents,
        training,
        output,
        mode=args.mode,
        device_name=args.device,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
