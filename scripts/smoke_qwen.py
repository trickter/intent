from __future__ import annotations

import argparse
import json
import os
import time

# Keep model loading offline: run download_model.py explicitly first so a
# network stall cannot look like an XPU compute stall.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import AutoTokenizer, DataCollatorWithPadding

from intent_classifier.config import load_intent_config, read_yaml
from intent_classifier.qwen import (
    EncodedIntentDataset,
    autocast_context,
    choose_device,
    load_base_model,
    prepare_trainable_model,
    synchronize,
    training_config_from_yaml,
)
from intent_classifier.data import IntentRecord


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one real Qwen forward/backward step.")
    parser.add_argument("--mode", choices=["head", "lora"], default="head")
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--intents", default="configs/intents.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow network access instead of requiring the model cache.",
    )
    args = parser.parse_args()
    if args.allow_download:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    intents = load_intent_config(args.intents)
    training = training_config_from_yaml(read_yaml(args.train_config))
    device = choose_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(training.model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_base_model(training, intents, tokenizer, training.attention)
    model = prepare_trainable_model(model, args.mode, training)
    model.to(device)
    record = IntentRecord(
        id="smoke",
        text="上海明天会下雨吗",
        intent="query_weather",
        group_id="smoke",
        source="human",
        language="zh-CN",
    )
    dataset = EncodedIntentDataset(
        [record], tokenizer, intents.label2id, training.max_length
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    batch = {
        name: value.to(device)
        for name, value in collator([dataset[0]]).items()
    }

    started = time.perf_counter()
    model.train()
    with autocast_context(device):
        output = model(**batch, use_cache=False)
    output.loss.backward()
    synchronize(device)
    elapsed = time.perf_counter() - started
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        json.dumps(
            {
                "status": "ok",
                "device": str(device),
                "mode": args.mode,
                "loss": float(output.loss.detach().cpu()),
                "logits_shape": list(output.logits.shape),
                "trainable_parameters": trainable,
                "forward_backward_seconds": elapsed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
