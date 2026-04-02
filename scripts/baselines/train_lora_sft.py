import argparse
import os
import random
from typing import List, Optional

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.utils import build_llama_prompt, is_llama_model_name


DEFAULT_TARGET_LAYERS = "18-25"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_layer_spec(spec: str, num_layers: Optional[int]) -> Optional[List[int]]:
    if not spec:
        return None
    if spec == "auto":
        if num_layers is None:
            return None
        start = max(0, num_layers - 8)
        return list(range(start, num_layers))
    layers: List[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_str, end_str = chunk.split("-", 1)
            start = int(start_str.strip())
            end = int(end_str.strip())
            if end < start:
                start, end = end, start
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(chunk))
    return sorted(set(layers))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple LoRA SFT baseline.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--prompt_format",
        type=str,
        choices=("auto", "raw", "human_assistant", "chat_template"),
        default="auto",
        help=(
            "How to format prompts. 'auto' uses chat_template for llama models "
            "and human_assistant for others."
        ),
    )
    parser.add_argument(
        "--append_eos",
        action="store_true",
        help="Append eos token to the full prompt+response text.",
    )
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
    )
    parser.add_argument(
        "--lora_target_layers",
        type=str,
        default="auto",
        help=(
            "Comma-separated layer indices or ranges (e.g., '0-5,8,10-12'). "
            "Use 'auto' to target the last 8 layers."
        ),
    )
    parser.add_argument(
        "--lora_layers_pattern",
        type=str,
        default="model.layers",
        help="Module path prefix used to identify layer indices.",
    )
    return parser.parse_args()


def load_dataset_from_disk(path: str) -> Dataset:
    dataset = load_from_disk(path)
    if isinstance(dataset, DatasetDict):
        if "train" in dataset:
            return dataset["train"]
        split = list(dataset.keys())[0]
        return dataset[split]
    return dataset


def resolve_prompt_format(
    requested: str,
    model_path: str,
    default_format: str,
    tokenizer: AutoTokenizer,
) -> str:
    if requested != "auto":
        return requested
    if getattr(tokenizer, "chat_template", None):
        return "chat_template"
    if is_llama_model_name(model_path):
        return "chat_template"
    return default_format


def build_prompt_and_full_text(
    prompt: str,
    response: str,
    tokenizer: AutoTokenizer,
    prompt_format: str,
    append_eos: bool,
) -> tuple[str, str]:
    if prompt_format == "chat_template":
        prompt_text = build_llama_prompt(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        full_text = build_llama_prompt(
            tokenizer,
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            add_generation_prompt=False,
        )
    elif prompt_format == "human_assistant":
        prompt_text = f"\n\nHuman: {prompt}\n\nAssistant: "
        full_text = f"{prompt_text}{response}"
    else:
        prompt_text = prompt
        full_text = f"{prompt}{response}"
    if append_eos and tokenizer.eos_token:
        if not full_text.endswith(tokenizer.eos_token):
            full_text = f"{full_text}{tokenizer.eos_token}"
    return prompt_text, full_text


def prepare_sft_dataset(dataset: Dataset) -> Dataset:
    def extract_row(row):
        return {
            "prompt": row["prompt"],
            "response": row["chosen"][1]["content"],
        }

    return dataset.map(
        extract_row,
        remove_columns=dataset.column_names,
        desc="Extracting chosen responses",
    )


def build_collate_fn(
    tokenizer: AutoTokenizer,
    max_length: int,
    prompt_format: str,
    append_eos: bool,
):
    def tokenize_example(prompt: str, response: str):
        formatted_prompt, full_text = build_prompt_and_full_text(
            prompt, response, tokenizer, prompt_format, append_eos
        )
        prompt_ids = tokenizer(
            formatted_prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        ).input_ids
        full = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )
        full_ids = full.input_ids
        if not full_ids:
            return None
        response_start = min(len(prompt_ids), len(full_ids))
        if response_start >= len(full_ids):
            return None
        labels = full_ids.copy()
        labels[:response_start] = [-100] * response_start
        return {
            "input_ids": full_ids,
            "attention_mask": full.attention_mask,
            "labels": labels,
            "prompt": prompt,
            "response": response,
        }

    def collate(batch):
        items = []
        for row in batch:
            prompt = row["prompt"] or ""
            response = row["response"] or ""
            item = tokenize_example(prompt, response)
            if item is None:
                continue
            items.append(item)

        if not items:
            return None

        model_inputs = tokenizer.pad(
            {
                "input_ids": [x["input_ids"] for x in items],
                "attention_mask": [x["attention_mask"] for x in items],
            },
            padding=True,
            return_tensors="pt",
        )
        max_len = model_inputs["input_ids"].shape[1]
        labels = []
        for item in items:
            padded = item["labels"] + [-100] * (max_len - len(item["labels"]))
            labels.append(padded[:max_len])
        model_inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        model_inputs["prompt"] = [x["prompt"] for x in items]
        model_inputs["response"] = [x["response"] for x in items]
        return model_inputs

    return collate


def tensor_stats(name: str, tensor: torch.Tensor) -> str:
    tensor = tensor.detach()
    return (
        f"{name}: shape={tuple(tensor.shape)} "
        f"min={tensor.min().item():.3g} max={tensor.max().item():.3g} "
        f"mean={tensor.mean().item():.3g} "
        f"nan={torch.isnan(tensor).any().item()} "
        f"inf={torch.isinf(tensor).any().item()}"
    )


def resolve_target_modules(
    model: torch.nn.Module,
    target_suffixes: List[str],
    layers_to_transform: Optional[List[int]],
    layers_pattern: str,
) -> List[str]:
    if not target_suffixes:
        return []
    if layers_to_transform is None:
        layers_to_transform = []
    layers_pattern = layers_pattern.rstrip(".")
    layer_prefixes = (
        [f"{layers_pattern}.{layer}." for layer in layers_to_transform]
        if layers_to_transform
        else None
    )
    matched = []
    for name, _ in model.named_modules():
        if layer_prefixes is not None and not any(
            name.startswith(prefix) for prefix in layer_prefixes
        ):
            continue
        if any(name.endswith(suffix) for suffix in target_suffixes):
            matched.append(name)
    return matched


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.autograd.set_detect_anomaly(True)

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise SystemExit(
            "peft is required for LoRA training; please install it in the environment."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(
        args.prompt_format,
        args.model_path,
        default_format="human_assistant",
        tokenizer=tokenizer,
    )
    append_eos = args.append_eos or prompt_format == "chat_template"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype
    ).to(device)
    model.config.use_cache = False

    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    num_layers = getattr(model.config, "num_hidden_layers", None)
    layers_to_transform = parse_layer_spec(args.lora_target_layers, num_layers)
    resolved_modules = resolve_target_modules(
        model,
        target_modules,
        layers_to_transform,
        args.lora_layers_pattern,
    )
    if not resolved_modules:
        raise SystemExit(
            "No LoRA target modules matched; check --lora_target_modules "
            "and --lora_target_layers."
        )
    print(f"Resolved {len(resolved_modules)} LoRA target modules.", flush=True)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=resolved_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.train()
    model.print_trainable_parameters()

    dataset = load_dataset_from_disk(args.dataset_path)
    dataset = prepare_sft_dataset(dataset)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    collate_fn = build_collate_fn(
        tokenizer, args.max_length, prompt_format, append_eos
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    step = 0
    for epoch in range(args.epochs):
        for batch in dataloader:
            if batch is None:
                continue
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            if not torch.isfinite(loss):
                print("loss is non-finite; skipping step", flush=True)
                print(tensor_stats("loss", loss), flush=True)
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue

            loss.backward()

            if (step + 1) % args.gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                if not torch.isfinite(grad_norm):
                    print("grad_norm is non-finite; skipping optimizer step", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                print(
                    f"epoch={epoch} step={step} loss={loss.item():.4f}",
                    flush=True,
                )
                print(tensor_stats("loss", loss), flush=True)
            step += 1

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
