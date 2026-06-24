from __future__ import annotations

import argparse
import json

from intent_classifier import IntentPredictor
from intent_classifier.evaluation import benchmark_latency, write_json


DEFAULT_TEXTS = [
    "上海明天会下雨吗",
    "把这句话翻译成英文",
    "写一个 Python 快速排序",
    "你好",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure warmed-up single-item prediction latency.")
    parser.add_argument("--model", default="outputs/qwen-lora")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    predictor = IntentPredictor(args.model, device=args.device)
    result = benchmark_latency(
        predictor.predict,
        DEFAULT_TEXTS,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    output = args.output or f"{args.model}/latency.json"
    write_json(result, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

