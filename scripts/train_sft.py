"""Reproduce the supervised fine-tuning (SFT) used for DSPA models.

We adapted this method from RAHF (Liu et al., 2024). This consolidated
entrypoint records the model-family-specific hyperparameters used for the
Gemma-2 and Qwen3 models in the paper. All profiles consume the corresponding
published 512-token HH-RLHF dataset through the same training path.

Examples
--------
Gemma-2-2B::

    python -m scripts.train_sft --profile gemma-2-2b --output-dir outputs/gemma-2-2b-sft

Gemma-2-9B::

    python -m scripts.train_sft --profile gemma-2-9b --output-dir outputs/gemma-2-9b-sft

Qwen3-8B with the exact pretokenized dataset used in our run::

    python -m scripts.train_sft --profile qwen3-8b --output-dir outputs/qwen3-8b-sft

To rebuild either profile's tokenized dataset from public HH-RLHF, add
``--rebuild-tokenized-data``. That path reproduces the shared preprocessing
pipeline: format both chosen and rejected conversations with the selected
tokenizer, shuffle responses with seed 42, concatenate their tokens, split into
512-token chunks, and drop the final incomplete chunk.
"""

from __future__ import annotations

import argparse
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RAW_HH_DATASET = "Anthropic/hh-rlhf"
GEMMA_TOKENIZED_DATASET = "james-wedgwood/hhrlhf-gemma-tokenized"
QWEN_TOKENIZED_DATASET = "james-wedgwood/hhrlhf-qwen3-8b-tokenized"


@dataclass(frozen=True)
class Profile:
    model_name: str
    tokenizer_name: str
    data_path: str
    max_length: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    optimizer: str
    save_steps: int
    data_format: str


PROFILES = {
    "gemma-2-2b": Profile(
        model_name="google/gemma-2-2b",
        tokenizer_name="google/gemma-2-2b",
        data_path=GEMMA_TOKENIZED_DATASET,
        max_length=512,
        per_device_batch_size=2,
        gradient_accumulation_steps=32,
        optimizer="paged_adamw_32bit",
        save_steps=500,
        data_format="tokenized",
    ),
    "gemma-2-9b": Profile(
        model_name="google/gemma-2-9b",
        tokenizer_name="google/gemma-2-9b",
        data_path=GEMMA_TOKENIZED_DATASET,
        max_length=512,
        per_device_batch_size=1,
        gradient_accumulation_steps=64,
        optimizer="adamw_torch",
        save_steps=100,
        data_format="tokenized",
    ),
    "qwen3-8b": Profile(
        model_name="Qwen/Qwen3-8B",
        tokenizer_name="Qwen/Qwen3-8B",
        data_path=QWEN_TOKENIZED_DATASET,
        max_length=512,
        per_device_batch_size=1,
        gradient_accumulation_steps=64,
        optimizer="adamw_torch",
        save_steps=500,
        data_format="tokenized",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--logging-dir", type=Path, default=Path("logs/sft"))
    parser.add_argument("--model-name", help="Override the profile's base model.")
    parser.add_argument("--tokenizer-name", help="Override the tokenizer.")
    parser.add_argument("--data-path", help="Override the profile's dataset path.")
    parser.add_argument(
        "--rebuild-tokenized-data",
        "--rebuild-qwen-data",
        dest="rebuild_tokenized_data",
        action="store_true",
        help=(
            "Rebuild the selected profile's token chunks from Anthropic/hh-rlhf. "
            "The old --rebuild-qwen-data spelling remains as an alias."
        ),
    )
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--per-device-train-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--deepspeed-config")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument(
        "--token",
        help="HF token; defaults to HF_TOKEN/HUGGINGFACE_HUB_TOKEN.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved configuration without loading model or data.",
    )
    return parser.parse_args()


def resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    profile = PROFILES[args.profile]
    return {
        "profile": args.profile,
        "model_name": args.model_name or profile.model_name,
        "tokenizer_name": args.tokenizer_name or args.model_name or profile.tokenizer_name,
        "data_path": args.data_path or (
            RAW_HH_DATASET if args.rebuild_tokenized_data else profile.data_path
        ),
        "data_format": (
            "raw_token_chunks" if args.rebuild_tokenized_data else profile.data_format
        ),
        "max_length": args.max_length or profile.max_length,
        "per_device_train_batch_size": (
            args.per_device_train_batch_size or profile.per_device_batch_size
        ),
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps or profile.gradient_accumulation_steps
        ),
        "optimizer": profile.optimizer,
        "save_steps": args.save_steps or profile.save_steps,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_ratio": args.warmup_ratio,
        "seed": args.seed,
        "output_dir": str(args.output_dir),
        "logging_dir": str(args.logging_dir),
        "deepspeed": args.deepspeed_config or (
            str(
                Path(__file__).resolve().parents[1]
                / "configs"
                / "deepspeed_zero3_bf16.json"
            )
            if args.profile == "gemma-2-9b"
            else None
        ),
        "resume_from_checkpoint": args.resume_from_checkpoint,
    }


def format_anthropic_gemma(text: str, eos_token: str) -> str:
    """Match the original RAHF/DSPA Gemma chosen-response formatting."""
    formatted = (
        text.strip()
        .replace("\n\nHuman:", f" {eos_token}\n\nHuman:")
        .replace("\n\nhuman:", f" {eos_token}\n\nhuman:")
    )
    return f"{formatted} {eos_token}"


def hh_to_messages(text: str) -> list[dict[str, str]]:
    parts = re.split(
        r"(?:^|\n\n)(Human|Assistant|human|assistant):",
        text.strip(),
    )
    messages: list[dict[str, str]] = []
    for index in range(1, len(parts), 2):
        content = parts[index + 1].strip()
        if content:
            messages.append(
                {
                    "role": "user" if parts[index].lower() == "human" else "assistant",
                    "content": content,
                }
            )
    return messages


def prepare_gemma_dataset(dataset: Any, tokenizer: Any, max_length: int) -> Any:
    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        texts = [
            format_anthropic_gemma(text, tokenizer.eos_token)
            for text in batch["chosen"]
        ]
        encoded = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        encoded["labels"] = [ids.copy() for ids in encoded["input_ids"]]
        return encoded

    return dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Formatting chosen HH-RLHF conversations for Gemma",
    )


def prepare_token_chunks(
    dataset: Any,
    tokenizer: Any,
    context_size: int,
    seed: int,
) -> Any:
    """Reproduce the shared Gemma/Qwen packed HH-RLHF preprocessing."""
    from datasets import Dataset

    def render(text: str) -> str:
        if getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(
                hh_to_messages(text),
                tokenize=False,
                add_generation_prompt=False,
            )
            if tokenizer.eos_token and not rendered.endswith(tokenizer.eos_token):
                rendered += tokenizer.eos_token
            return rendered
        return format_anthropic_gemma(text, tokenizer.eos_token)

    responses = [render(text) for text in dataset["chosen"]]
    responses.extend(render(text) for text in dataset["rejected"])
    random.Random(seed).shuffle(responses)

    all_ids: list[int] = []
    for response in responses:
        all_ids.extend(tokenizer.encode(response, add_special_tokens=False))
    usable = len(all_ids) - (len(all_ids) % context_size)
    chunks = [
        all_ids[start : start + context_size]
        for start in range(0, usable, context_size)
    ]
    return Dataset.from_dict({"input_ids": chunks})


def main() -> None:
    args = parse_args()
    config = resolved_config(args)
    print("Resolved DSPA SFT configuration:", flush=True)
    for key, value in config.items():
        print(f"  {key}: {value}", flush=True)
    if args.dry_run:
        return

    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGINGFACE_HUB_TOKEN"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer_name"],
        token=token,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_data = load_dataset(config["data_path"], split="train", token=token)
    if config["data_format"] == "raw_gemma":
        train_data = prepare_gemma_dataset(train_data, tokenizer, config["max_length"])
    elif config["data_format"] == "raw_token_chunks":
        train_data = prepare_token_chunks(
            train_data,
            tokenizer,
            config["max_length"],
            config["seed"],
        )
    elif "input_ids" not in train_data.column_names:
        raise ValueError(
            f"Tokenized dataset must contain input_ids; got {train_data.column_names}"
        )

    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        token=token,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.logging_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=args.logging_dir,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        num_train_epochs=config["num_train_epochs"],
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_ratio=config["warmup_ratio"],
        seed=config["seed"],
        bf16=True,
        gradient_checkpointing=True,
        optim=config["optimizer"],
        logging_steps=1,
        save_strategy="steps",
        save_steps=config["save_steps"],
        save_safetensors=True,
        report_to="none",
        deepspeed=config["deepspeed"],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train(resume_from_checkpoint=config["resume_from_checkpoint"])

    final_dir = args.output_dir / "final_checkpoint"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final model and tokenizer to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
