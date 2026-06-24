from __future__ import annotations

import argparse
import json

from intent_classifier.config import read_yaml
from intent_classifier.reporting import build_modeling_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare baseline and Qwen experiment reports.")
    parser.add_argument("--baseline", default="outputs/baseline/report.json")
    parser.add_argument("--qwen", default="outputs/qwen-lora/report.json")
    parser.add_argument("--latency", default="outputs/qwen-lora/latency.json")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--output", default="reports/modeling_report.json")
    args = parser.parse_args()

    training = read_yaml(args.train_config)
    report = build_modeling_report(
        args.baseline,
        args.qwen,
        args.output,
        training["acceptance"],
        latency_path=args.latency,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
