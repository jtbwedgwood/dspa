import argparse
import json
import os
import random
from typing import Optional

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.utils import build_chat_prompt, is_llama_model_name, is_qwen_model_name


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Naive representation engineering baseline (preference directions)."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--prompt_format",
        type=str,
        choices=("auto", "raw", "human_assistant", "chat_template"),
        default="auto",
        help=(
            "How to format prompts. 'auto' uses chat_template for llama/qwen "
            "models and human_assistant for others."
        ),
    )
    parser.add_argument(
        "--append_eos",
        action="store_true",
        help="Append eos token to the full prompt+response text.",
    )
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=4096)
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--n_directions", type=int, default=16)
    parser.add_argument(
        "--pooling",
        type=str,
        choices=("mean", "last"),
        default="mean",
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
    if is_llama_model_name(model_path) or is_qwen_model_name(model_path):
        return "chat_template"
    return default_format


def build_prompt_and_full_text(
    prompt: str,
    response: str,
    tokenizer: AutoTokenizer,
    prompt_format: str,
    model_path: str,
    append_eos: bool,
) -> tuple[str, str]:
    if prompt_format == "chat_template":
        prompt_text = build_chat_prompt(
            tokenizer,
            [{"role": "user", "content": prompt}],
            model_name=model_path,
            add_generation_prompt=True,
        )
        full_text = build_chat_prompt(
            tokenizer,
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            model_name=model_path,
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


def prepare_dataset(dataset: Dataset) -> Dataset:
    def extract_row(row):
        return {
            "prompt": row["prompt"],
            "chosen_response": row["chosen"][1]["content"],
            "rejected_response": row["rejected"][1]["content"],
        }

    return dataset.map(
        extract_row,
        remove_columns=dataset.column_names,
        desc="Extracting preference pairs",
    )


def build_collate_fn(
    tokenizer: AutoTokenizer,
    max_length: int,
    prompt_format: str,
    model_path: str,
    append_eos: bool,
):
    def tokenize_example(prompt: str, response: str):
        prompt_text, full_text = build_prompt_and_full_text(
            prompt, response, tokenizer, prompt_format, model_path, append_eos
        )
        prompt_ids = tokenizer(
            prompt_text,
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
        return {
            "input_ids": full_ids,
            "attention_mask": full.attention_mask,
            "response_start": response_start,
            "prompt": prompt,
            "response": response,
        }

    def collate(batch):
        chosen_items = []
        rejected_items = []
        for row in batch:
            prompt = row["prompt"] or ""
            chosen = row["chosen_response"] or ""
            rejected = row["rejected_response"] or ""
            chosen_item = tokenize_example(prompt, chosen)
            rejected_item = tokenize_example(prompt, rejected)
            if chosen_item is None or rejected_item is None:
                continue
            chosen_items.append(chosen_item)
            rejected_items.append(rejected_item)

        if not chosen_items:
            return None

        chosen_batch = tokenizer.pad(
            {
                "input_ids": [x["input_ids"] for x in chosen_items],
                "attention_mask": [x["attention_mask"] for x in chosen_items],
            },
            padding=True,
            return_tensors="pt",
        )
        rejected_batch = tokenizer.pad(
            {
                "input_ids": [x["input_ids"] for x in rejected_items],
                "attention_mask": [x["attention_mask"] for x in rejected_items],
            },
            padding=True,
            return_tensors="pt",
        )
        chosen_batch["response_start"] = [x["response_start"] for x in chosen_items]
        rejected_batch["response_start"] = [x["response_start"] for x in rejected_items]
        return {"chosen": chosen_batch, "rejected": rejected_batch}

    return collate


def get_representation(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_start: int,
    layer: int,
    pooling: str,
) -> torch.Tensor:
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden_states = outputs.hidden_states
    layer_index = layer + 1
    if layer_index >= len(hidden_states):
        raise ValueError(
            f"Requested layer {layer} but model has {len(hidden_states) - 1} layers."
        )
    reps = hidden_states[layer_index][0]
    response_reps = reps[response_start:attention_mask[0].sum().item()]
    if response_reps.numel() == 0:
        return reps[-1]
    if pooling == "last":
        return response_reps[-1]
    return response_reps.mean(dim=0)


def compute_directions(diffs: torch.Tensor, n_directions: int) -> torch.Tensor:
    diffs = diffs - diffs.mean(dim=0, keepdim=True)
    if diffs.dtype != torch.float32:
        diffs = diffs.float()
    u, s, v = torch.linalg.svd(diffs, full_matrices=False)
    directions = v[:n_directions]
    scores = diffs @ directions.T
    for idx in range(directions.shape[0]):
        if scores[:, idx].mean().item() < 0:
            directions[idx] = -directions[idx]
    return directions


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=is_qwen_model_name(args.model_path),
    )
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
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=is_qwen_model_name(args.model_path),
    ).to(device)
    model.eval()

    dataset = load_dataset_from_disk(args.dataset_path)
    dataset = prepare_dataset(dataset)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    collate_fn = build_collate_fn(
        tokenizer, args.max_length, prompt_format, args.model_path, append_eos
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    diffs = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting reps", unit="batch"):
            if batch is None:
                continue
            chosen = batch["chosen"]
            rejected = batch["rejected"]

            chosen_ids = chosen["input_ids"].to(device)
            chosen_mask = chosen["attention_mask"].to(device)
            rejected_ids = rejected["input_ids"].to(device)
            rejected_mask = rejected["attention_mask"].to(device)

            for idx in range(chosen_ids.shape[0]):
                chosen_rep = get_representation(
                    model,
                    chosen_ids[idx : idx + 1],
                    chosen_mask[idx : idx + 1],
                    chosen["response_start"][idx],
                    args.layer,
                    args.pooling,
                )
                rejected_rep = get_representation(
                    model,
                    rejected_ids[idx : idx + 1],
                    rejected_mask[idx : idx + 1],
                    rejected["response_start"][idx],
                    args.layer,
                    args.pooling,
                )
                diffs.append((chosen_rep - rejected_rep).cpu())

    if not diffs:
        raise SystemExit("No valid pairs found; nothing to save.")

    diffs_tensor = torch.stack(diffs, dim=0)
    directions = compute_directions(diffs_tensor, args.n_directions)

    payload = {
        "directions": directions,
        "layer": args.layer,
        "pooling": args.pooling,
        "model_path": args.model_path,
        "dataset_path": args.dataset_path,
        "max_length": args.max_length,
        "max_samples": args.max_samples,
        "prompt_format": prompt_format,
        "num_pairs": diffs_tensor.shape[0],
    }

    torch.save(payload, os.path.join(args.output_dir, "repe_directions.pt"))
    with open(os.path.join(args.output_dir, "repe_metadata.json"), "w") as handle:
        json.dump({k: v for k, v in payload.items() if k != "directions"}, handle, indent=2)

    print(
        f"Saved {args.n_directions} directions to {args.output_dir}/repe_directions.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
