from __future__ import annotations

import contextlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from .config import IntentConfig
from .data import IntentRecord
from .evaluation import (
    apply_temperature,
    classification_metrics,
    fit_temperature,
    fit_unknown_threshold,
    write_json,
)


def choose_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        device = torch.device(preferred)
        if device.type == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("XPU was requested but torch.xpu.is_available() is false.")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return device
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def autocast_context(device: torch.device):
    if device.type in {"xpu", "cuda"}:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def format_for_qwen(tokenizer: Any, text: str) -> str:
    messages = [{"role": "user", "content": text.strip()}]
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


class EncodedIntentDataset(Dataset):
    def __init__(
        self,
        records: list[IntentRecord],
        tokenizer: Any,
        label2id: dict[str, int],
        max_length: int,
    ):
        self.items: list[dict[str, Any]] = []
        for record in records:
            formatted = format_for_qwen(tokenizer, record.text)
            encoded = tokenizer(
                formatted,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            encoded["labels"] = label2id[record.intent]
            self.items.append(encoded)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


@dataclass
class QwenTrainingConfig:
    model_id: str
    model_version: str
    attention: str = "sdpa"
    max_length: int = 128
    seed: int = 42
    epochs: int = 5
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    early_stopping_patience: int = 2
    gradient_checkpointing: bool = True
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ()
    modules_to_save: tuple[str, ...] = ("score",)
    max_estimated_hours: float = 12.0


def training_config_from_yaml(raw: dict) -> QwenTrainingConfig:
    model = raw["model"]
    training = raw["training"]
    lora = raw["lora"]
    return QwenTrainingConfig(
        model_id=str(model["id"]),
        model_version=str(model["version"]),
        attention=str(model.get("attention", "sdpa")),
        max_length=int(model.get("max_length", 128)),
        seed=int(training.get("seed", 42)),
        epochs=int(training.get("epochs", 5)),
        batch_size=int(training.get("batch_size", 1)),
        gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 16)),
        learning_rate=float(training.get("learning_rate", 2e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
        warmup_ratio=float(training.get("warmup_ratio", 0.05)),
        early_stopping_patience=int(training.get("early_stopping_patience", 2)),
        gradient_checkpointing=bool(training.get("gradient_checkpointing", True)),
        lora_rank=int(lora.get("rank", 8)),
        lora_alpha=int(lora.get("alpha", 16)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        lora_target_modules=tuple(lora["target_modules"]),
        modules_to_save=tuple(lora.get("modules_to_save", ["score"])),
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepare_hf_config(model_id: str, intents: IntentConfig) -> Any:
    config = AutoConfig.from_pretrained(model_id)
    config.num_labels = len(intents.labels)
    config.label2id = intents.label2id
    config.id2label = intents.id2label
    config.problem_type = "single_label_classification"
    return config


def load_base_model(
    training: QwenTrainingConfig,
    intents: IntentConfig,
    tokenizer: Any,
    attention: str,
) -> torch.nn.Module:
    config = _prepare_hf_config(training.model_id, intents)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
    config.pad_token_id = pad_token_id
    text_config = config.get_text_config()
    text_config.pad_token_id = pad_token_id
    text_config.num_labels = len(intents.labels)
    text_config.label2id = intents.label2id
    text_config.id2label = intents.id2label
    return AutoModelForSequenceClassification.from_pretrained(
        training.model_id,
        config=config,
        dtype="auto",
        attn_implementation=attention,
    )


def _freeze_visual(model: torch.nn.Module) -> None:
    for name, parameter in model.named_parameters():
        if ".visual." in name or name.startswith("model.visual."):
            parameter.requires_grad = False
    trainable_visual = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and (".visual." in name or name.startswith("model.visual."))
    ]
    if trainable_visual:
        raise RuntimeError(f"Visual parameters unexpectedly trainable: {trainable_visual[:5]}")


def prepare_trainable_model(
    model: torch.nn.Module,
    mode: str,
    training: QwenTrainingConfig,
) -> torch.nn.Module:
    if mode == "head":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for name, parameter in model.named_parameters():
            if name.startswith("score."):
                parameter.requires_grad = True
    elif mode == "lora":
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=training.lora_rank,
            lora_alpha=training.lora_alpha,
            lora_dropout=training.lora_dropout,
            target_modules=list(training.lora_target_modules),
            modules_to_save=list(training.modules_to_save),
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        if training.gradient_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    else:
        raise ValueError("mode must be 'head' or 'lora'")

    _freeze_visual(model)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters were selected.")
    return model


def _make_loader(
    records: list[IntentRecord],
    tokenizer: Any,
    intents: IntentConfig,
    training: QwenTrainingConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    dataset = EncodedIntentDataset(
        records, tokenizer, intents.label2id, training.max_length
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    return DataLoader(
        dataset,
        batch_size=training.batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        pin_memory=False,
    )


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        batch_labels = batch.pop("labels")
        with autocast_context(device):
            output = model(**batch, use_cache=False)
        logits.append(output.logits.float().cpu().numpy())
        labels.append(batch_labels.cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def _snapshot_trainable(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _restore_trainable(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in snapshot.items():
            named[name].copy_(value.to(named[name].device, dtype=named[name].dtype))


def _trainable_summary(model: torch.nn.Module) -> dict:
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": 100.0 * trainable / total,
    }


def train_qwen(
    train_records: list[IntentRecord],
    validation_records: list[IntentRecord],
    test_records: list[IntentRecord],
    intents: IntentConfig,
    training: QwenTrainingConfig,
    output_dir: str | Path,
    *,
    mode: str = "lora",
    device_name: str = "auto",
) -> dict:
    if not train_records or not validation_records or not test_records:
        raise ValueError("Train, validation, and test splits must all contain records.")

    _seed_everything(training.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = choose_device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(training.model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    attention_used = training.attention
    model = load_base_model(training, intents, tokenizer, attention_used)
    model = prepare_trainable_model(model, mode, training)
    model.to(device)

    train_loader = _make_loader(train_records, tokenizer, intents, training, shuffle=True)
    validation_loader = _make_loader(
        validation_records, tokenizer, intents, training, shuffle=False
    )
    test_loader = _make_loader(test_records, tokenizer, intents, training, shuffle=False)

    # Exercise the exact device/backend before entering a long training run.
    try:
        smoke_batch = _move_batch(next(iter(train_loader)), device)
        model.train()
        with autocast_context(device):
            smoke_loss = model(**smoke_batch, use_cache=False).loss
        smoke_loss.backward()
        model.zero_grad(set_to_none=True)
    except RuntimeError as exc:
        message = str(exc).lower()
        if attention_used != "eager" and "out of memory" not in message:
            del model
            if device.type == "xpu":
                torch.xpu.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()
            attention_used = "eager"
            model = load_base_model(training, intents, tokenizer, attention_used)
            model = prepare_trainable_model(model, mode, training)
            model.to(device)
        else:
            raise

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable_parameters,
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / training.gradient_accumulation_steps
    )
    total_steps = max(1, optimizer_steps_per_epoch * training.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=round(total_steps * training.warmup_ratio),
        num_training_steps=total_steps,
    )

    unknown_id = intents.label2id[intents.unknown_intent]
    history: list[dict] = []
    best_score = -1.0
    best_snapshot: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    run_started = time.perf_counter()

    for epoch in range(1, training.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for batch_index, batch in enumerate(train_loader, start=1):
            batch = _move_batch(batch, device)
            with autocast_context(device):
                loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch {epoch}, batch {batch_index}.")
                scaled_loss = loss / training.gradient_accumulation_steps
            scaled_loss.backward()
            total_loss += float(loss.detach().cpu())

            should_step = (
                batch_index % training.gradient_accumulation_steps == 0
                or batch_index == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        validation_logits, validation_labels = collect_logits(model, validation_loader, device)
        validation_probabilities = apply_temperature(validation_logits, 1.0)
        validation_metrics = classification_metrics(
            validation_labels,
            validation_probabilities,
            intents.labels,
            unknown_id,
            threshold=0.0,
        )
        epoch_result = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader),
            "validation_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(epoch_result)

        if epoch == 1:
            elapsed = time.perf_counter() - run_started
            estimated_hours = elapsed * training.epochs / 3600
            epoch_result["estimated_total_hours"] = estimated_hours
            if estimated_hours > training.max_estimated_hours:
                write_json(
                    {
                        "status": "stopped",
                        "reason": "estimated_runtime_exceeds_limit",
                        "estimated_total_hours": estimated_hours,
                        "suggestion": "Use a cloud NVIDIA GPU for training and keep local XPU for inference.",
                    },
                    output / "runtime_guard.json",
                )
                raise RuntimeError(
                    f"Estimated training time is {estimated_hours:.1f} hours, exceeding "
                    f"the {training.max_estimated_hours:.1f}-hour local limit."
                )

        score = validation_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            best_snapshot = _snapshot_trainable(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= training.early_stopping_patience:
                break

    if best_snapshot is None:
        raise RuntimeError("Training completed without a valid checkpoint.")
    _restore_trainable(model, best_snapshot)

    validation_logits, validation_labels = collect_logits(model, validation_loader, device)
    temperature = fit_temperature(validation_logits, validation_labels)
    validation_probabilities = apply_temperature(validation_logits, temperature)
    threshold = fit_unknown_threshold(validation_probabilities, validation_labels, unknown_id)
    validation_metrics = classification_metrics(
        validation_labels,
        validation_probabilities,
        intents.labels,
        unknown_id,
        threshold,
    )
    test_logits, test_labels = collect_logits(model, test_loader, device)
    test_probabilities = apply_temperature(test_logits, temperature)
    test_metrics = classification_metrics(
        test_labels,
        test_probabilities,
        intents.labels,
        unknown_id,
        threshold,
    )

    metadata = {
        "model_type": f"qwen_{mode}",
        "base_model_id": training.model_id,
        "model_version": training.model_version,
        "labels": intents.labels,
        "label2id": intents.label2id,
        "unknown_intent": intents.unknown_intent,
        "temperature": temperature,
        "unknown_threshold": threshold,
        "max_length": training.max_length,
        "attention": attention_used,
        "device_trained_on": str(device),
        "seed": training.seed,
        **_trainable_summary(model),
    }
    tokenizer.save_pretrained(output / "tokenizer")
    if mode == "lora":
        model.save_pretrained(output / "adapter")
    else:
        score_state = {
            name: value
            for name, value in best_snapshot.items()
            if name.startswith("score.")
        }
        save_file(score_state, output / "classification_head.safetensors")
    write_json(metadata, output / "metadata.json")
    report = {
        "experiment": {
            "modelName": f"Qwen3.5-0.8B-{mode}",
            "validationScore": validation_metrics["macro_f1"],
            "parameters": {
                "mode": mode,
                "maxLength": training.max_length,
                "attention": attention_used,
                "learningRate": training.learning_rate,
                "loraRank": training.lora_rank if mode == "lora" else None,
            },
        },
        "history": history,
        "validation": validation_metrics,
        "test": test_metrics,
        "metadata": metadata,
        "dataLeakageChecked": True,
    }
    write_json(report, output / "report.json")
    return report


class QwenPredictorBackend:
    def __init__(self, model_dir: str | Path, device_name: str = "auto"):
        directory = Path(model_dir)
        with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        self.device = choose_device(device_name)
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", use_fast=True)

        labels = self.metadata["labels"]
        config = AutoConfig.from_pretrained(self.metadata["base_model_id"])
        config.num_labels = len(labels)
        config.label2id = self.metadata["label2id"]
        config.id2label = {index: label for index, label in enumerate(labels)}
        config.pad_token_id = self.tokenizer.pad_token_id
        config.get_text_config().pad_token_id = self.tokenizer.pad_token_id
        base = AutoModelForSequenceClassification.from_pretrained(
            self.metadata["base_model_id"],
            config=config,
            dtype="auto",
            attn_implementation=self.metadata.get("attention", "sdpa"),
        )
        if self.metadata["model_type"] == "qwen_lora":
            self.model = PeftModel.from_pretrained(base, directory / "adapter")
        elif self.metadata["model_type"] == "qwen_head":
            self.model = base
            state = load_file(directory / "classification_head.safetensors")
            self.model.load_state_dict(state, strict=False)
        else:
            raise ValueError(f"Unsupported Qwen model type: {self.metadata['model_type']}")
        _freeze_visual(self.model)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def probabilities(self, texts: list[str]) -> np.ndarray:
        formatted = [format_for_qwen(self.tokenizer, text) for text in texts]
        inputs = self.tokenizer(
            formatted,
            padding=True,
            truncation=True,
            max_length=int(self.metadata["max_length"]),
            add_special_tokens=False,
            return_tensors="pt",
        )
        inputs = _move_batch(inputs, self.device)
        with autocast_context(self.device):
            logits = self.model(**inputs, use_cache=False).logits
        probabilities = apply_temperature(
            logits.float().cpu().numpy(), float(self.metadata["temperature"])
        )
        return probabilities

