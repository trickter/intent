from __future__ import annotations

import argparse
import json

from intent_classifier import IntentPredictor


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict an intent.")
    parser.add_argument("text")
    parser.add_argument("--model", default="outputs/baseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    predictor = IntentPredictor(args.model, device=args.device)
    print(
        json.dumps(
            predictor.predict(args.text, top_k=args.top_k),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

