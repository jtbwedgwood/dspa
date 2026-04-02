import argparse
import json
import os
import random
import re
from typing import Optional

import torch
import torch.distributed as dist
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.baselines.dpo_helpers import (
    compute_response_start,
    extract_assistant_response,
    resolve_prompt_from_row,
)
from scripts.utils import build_chat_prompt, is_llama_model_name, is_qwen_model_name


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct Preference Optimization (DPO) for Llama chat finetunes."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Optional HF dataset name to load if dataset_path does not exist.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="HF split name when using --dataset_name.",
    )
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
        "--system",
        type=str,
        default=None,
        help="Optional system prompt to prepend in Llama chat format.",
    )
    parser.add_argument(
        "--append_eos",
        action="store_true",
        help="Append eos token to the full prompt+response text.",
    )
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--device_map",
        choices=("single", "auto"),
        default="single",
        help="Use single-GPU training or model-parallel loading across visible GPUs.",
    )
    parser.add_argument(
        "--max_memory_per_gpu_gib",
        type=int,
        default=44,
        help="Per-GPU memory cap (GiB) used when --device_map auto.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing on the policy model.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "adamw_8bit"),
        default="adamw_8bit",
        help="Optimizer to use for policy training.",
    )
    parser.add_argument(
        "--distributed_backend",
        choices=("none", "ddp", "deepspeed"),
        default="none",
        help="Distributed backend to use under torchrun.",
    )
    parser.add_argument(
        "--deepspeed_config",
        type=str,
        default=None,
        help="Path to DeepSpeed config JSON (required when --distributed_backend deepspeed).",
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--checkpoint_every_steps",
        type=int,
        default=1000,
        help="Save a DeepSpeed checkpoint every N optimizer steps (0 disables periodic saves).",
    )
    parser.add_argument(
        "--checkpoint_dir_name",
        type=str,
        default="checkpoints",
        help="Subdirectory under output_dir used for periodic DeepSpeed checkpoints.",
    )
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default="auto",
        help="Checkpoint tag to resume from ('auto' for latest, 'none' to disable).",
    )
    parser.add_argument(
        "--no_checkpoint_first_step",
        action="store_true",
        help="Disable forced checkpoint save at optimizer step 1.",
    )
    parser.add_argument(
        "--no_filter_invalid_examples",
        action="store_true",
        help="Disable pre-filtering rows that cannot form valid chosen/rejected targets.",
    )
    parser.add_argument(
        "--ref_8bit",
        action="store_true",
        help="Load the frozen reference model in 8-bit to reduce GPU memory.",
    )
    return parser.parse_args()


def load_preference_dataset(path: str, dataset_name: Optional[str], split: str) -> Dataset:
    if os.path.isdir(path):
        dataset = load_from_disk(path)
        if isinstance(dataset, DatasetDict):
            if "train" in dataset:
                return dataset["train"]
            split_name = list(dataset.keys())[0]
            return dataset[split_name]
        return dataset
    if not dataset_name:
        raise ValueError(
            f"Dataset path '{path}' not found and --dataset_name not provided."
        )
    return load_dataset(dataset_name, split=split)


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


def format_ultrafeedback_messages(
    prompt: str,
    response: Optional[str],
    tokenizer: AutoTokenizer,
    model_path: str,
    system_prompt: Optional[str],
    add_generation_prompt: bool,
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    if response is not None:
        messages.append({"role": "assistant", "content": response})
    return build_chat_prompt(
        tokenizer,
        messages,
        model_name=model_path,
        add_generation_prompt=add_generation_prompt,
    )


def build_prompt_and_full_text(
    prompt: str,
    response: str,
    tokenizer: AutoTokenizer,
    prompt_format: str,
    append_eos: bool,
    model_path: str,
    system_prompt: Optional[str],
) -> tuple[str, str]:
    if prompt_format == "chat_template":
        prompt_text = format_ultrafeedback_messages(
            prompt,
            response=None,
            tokenizer=tokenizer,
            model_path=model_path,
            system_prompt=system_prompt,
            add_generation_prompt=True,
        )
        full_text = format_ultrafeedback_messages(
            prompt,
            response=response,
            tokenizer=tokenizer,
            model_path=model_path,
            system_prompt=system_prompt,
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


def tokenize_preference_item(
    prompt: str,
    response: str,
    tokenizer: AutoTokenizer,
    max_length: int,
    prompt_format: str,
    append_eos: bool,
    model_path: str,
    system_prompt: Optional[str],
):
    prompt_text, full_text = build_prompt_and_full_text(
        prompt,
        response,
        tokenizer,
        prompt_format,
        append_eos,
        model_path,
        system_prompt,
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
    response_start = compute_response_start(prompt_ids, full_ids)
    if response_start is None:
        response_start = min(len(prompt_ids), len(full_ids))
    if response_start >= len(full_ids):
        return None
    return {
        "input_ids": full_ids,
        "attention_mask": full.attention_mask,
        "response_start": response_start,
    }


def filter_invalid_preference_rows(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int,
    prompt_format: str,
    append_eos: bool,
    model_path: str,
    system_prompt: Optional[str],
) -> Dataset:
    def is_valid(row):
        prompt = row["prompt"] or ""
        chosen = row["chosen"] or ""
        rejected = row["rejected"] or ""
        chosen_item = tokenize_preference_item(
            prompt,
            chosen,
            tokenizer,
            max_length,
            prompt_format,
            append_eos,
            model_path,
            system_prompt,
        )
        if chosen_item is None:
            return False
        rejected_item = tokenize_preference_item(
            prompt,
            rejected,
            tokenizer,
            max_length,
            prompt_format,
            append_eos,
            model_path,
            system_prompt,
        )
        return rejected_item is not None

    return dataset.filter(
        is_valid,
        desc="Filtering invalid preference rows",
    )


def prepare_dataset(dataset: Dataset, prompt_format: str) -> Dataset:
    def extract_row(row):
        prompt = resolve_prompt_from_row(row, prompt_format)
        if not prompt:
            prompt = row.get("prompt", "") or ""
        chosen = extract_assistant_response(row.get("chosen"))
        rejected = extract_assistant_response(row.get("rejected"))
        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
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
    append_eos: bool,
    model_path: str,
    system_prompt: Optional[str],
):
    def collate(batch):
        chosen_items = []
        rejected_items = []
        for row in batch:
            prompt = row["prompt"] or ""
            chosen = row["chosen"] or ""
            rejected = row["rejected"] or ""
            chosen_item = tokenize_preference_item(
                prompt,
                chosen,
                tokenizer,
                max_length,
                prompt_format,
                append_eos,
                model_path,
                system_prompt,
            )
            rejected_item = tokenize_preference_item(
                prompt,
                rejected,
                tokenizer,
                max_length,
                prompt_format,
                append_eos,
                model_path,
                system_prompt,
            )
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
        chosen_response_start = torch.tensor(
            [x["response_start"] for x in chosen_items], dtype=torch.long
        )
        rejected_response_start = torch.tensor(
            [x["response_start"] for x in rejected_items], dtype=torch.long
        )

        return {
            "chosen_input_ids": chosen_batch["input_ids"],
            "chosen_attention_mask": chosen_batch["attention_mask"],
            "chosen_response_start": chosen_response_start,
            "rejected_input_ids": rejected_batch["input_ids"],
            "rejected_attention_mask": rejected_batch["attention_mask"],
            "rejected_response_start": rejected_response_start,
        }

    return collate


def compute_sequence_logprobs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_start: torch.Tensor,
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    log_probs = torch.log_softmax(logits, dim=-1)
    shift_log_probs = log_probs[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    token_log_probs = shift_log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

    response_mask = torch.zeros_like(token_log_probs, dtype=torch.bool)
    for idx, start in enumerate(response_start.tolist()):
        start_idx = max(start - 1, 0)
        response_mask[idx, start_idx:] = True
    response_mask &= attention_mask[:, 1:].bool()

    token_log_probs = token_log_probs.masked_fill(~response_mask, 0.0)
    return token_log_probs.sum(dim=-1)


def setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def assert_finite(name: str, tensor: torch.Tensor, step: int) -> None:
    if torch.isfinite(tensor).all():
        return
    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        stats = "all values are non-finite"
    else:
        stats = f"min={finite.min().item():.6g} max={finite.max().item():.6g}"
    raise RuntimeError(f"Non-finite tensor detected for {name} at step {step}. {stats}")


def assert_token_id_range(
    input_ids: torch.Tensor,
    vocab_size: int,
    name: str,
    step: int,
) -> None:
    min_id = int(input_ids.min().item())
    max_id = int(input_ids.max().item())
    if min_id < 0 or max_id >= vocab_size:
        raise RuntimeError(
            f"Invalid token ids in {name} at step {step}: "
            f"min_id={min_id}, max_id={max_id}, vocab_size={vocab_size}"
        )


def list_checkpoint_tags(checkpoint_dir: str) -> list[str]:
    if not os.path.isdir(checkpoint_dir):
        return []
    tagged_steps: list[tuple[int, str]] = []
    for entry in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"step_(\d+)", entry)
        if not match:
            continue
        tagged_steps.append((int(match.group(1)), entry))
    tagged_steps.sort(key=lambda x: x[0])
    return [tag for _, tag in tagged_steps]


def resolve_resume_tag(resume_checkpoint: str, checkpoint_dir: str) -> Optional[str]:
    normalized = resume_checkpoint.strip().lower()
    if normalized == "none":
        return None
    if normalized == "auto":
        tags = list_checkpoint_tags(checkpoint_dir)
        return tags[-1] if tags else None
    return resume_checkpoint


def main() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed()
    is_main_process = rank == 0
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    set_seed(args.seed + rank)

    if args.dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,
        trust_remote_code=is_qwen_model_name(args.model_path),
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_format = resolve_prompt_format(
        args.prompt_format, args.model_path, "human_assistant", tokenizer
    )

    dataset = load_preference_dataset(
        args.dataset_path, args.dataset_name, args.dataset_split
    )
    dataset = prepare_dataset(dataset, prompt_format)
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    filter_invalid_examples = not args.no_filter_invalid_examples
    if filter_invalid_examples:
        before_len = len(dataset)
        dataset = filter_invalid_preference_rows(
            dataset,
            tokenizer,
            args.max_length,
            prompt_format,
            args.append_eos,
            args.model_path,
            args.system,
        )
        after_len = len(dataset)
        if is_main_process:
            print(
                f"Filtered invalid rows: kept {after_len}/{before_len} "
                f"(removed {before_len - after_len})",
                flush=True,
            )
    if len(dataset) == 0:
        raise RuntimeError("No valid rows remain after preprocessing/filtering.")

    collate_fn = build_collate_fn(
        tokenizer,
        args.max_length,
        prompt_format,
        args.append_eos,
        args.model_path,
        args.system,
    )
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
        if distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
    )

    use_deepspeed = args.distributed_backend == "deepspeed"
    use_ddp = args.distributed_backend == "ddp"
    if distributed and args.distributed_backend == "none":
        raise ValueError("WORLD_SIZE>1 but --distributed_backend=none. Use ddp or deepspeed.")
    if use_deepspeed and not args.deepspeed_config:
        raise ValueError("--deepspeed_config is required when --distributed_backend=deepspeed.")
    if distributed and not torch.cuda.is_available():
        raise ValueError("Distributed training requires CUDA.")

    if distributed:
        device = torch.device("cuda", local_rank)
        max_memory = None
        model_device_map = None
    else:
        use_model_parallel = args.device_map == "auto" and torch.cuda.device_count() > 1
        if torch.cuda.is_available():
            if use_model_parallel:
                device = None
                max_memory = {
                    idx: f"{args.max_memory_per_gpu_gib}GiB"
                    for idx in range(torch.cuda.device_count())
                }
                max_memory["cpu"] = "256GiB"
                model_device_map = "auto"
                if is_main_process:
                    print(
                        f"Using model parallel on {torch.cuda.device_count()} GPUs "
                        f"with max_memory={max_memory}",
                        flush=True,
                    )
            else:
                device = torch.device("cuda")
                max_memory = None
                model_device_map = None
        else:
            device = torch.device("cpu")
            max_memory = None
            model_device_map = None

    load_kwargs = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": is_qwen_model_name(args.model_path),
        "low_cpu_mem_usage": True,
    }
    if model_device_map is not None:
        load_kwargs["device_map"] = model_device_map
        load_kwargs["max_memory"] = max_memory

    policy = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        **load_kwargs,
    )
    ref_load_kwargs = dict(load_kwargs)
    if args.ref_8bit:
        if not torch.cuda.is_available():
            raise ValueError("--ref_8bit requires CUDA.")
        # Keep ref frozen and memory-light in distributed mode.
        ref_load_kwargs.pop("torch_dtype", None)
        ref_load_kwargs["load_in_8bit"] = True
        if distributed:
            ref_load_kwargs["device_map"] = {"": local_rank}
        elif model_device_map is None:
            ref_load_kwargs["device_map"] = "auto"
    ref = AutoModelForCausalLM.from_pretrained(args.model_path, **ref_load_kwargs)
    if device is not None:
        policy = policy.to(device)
        if not args.ref_8bit:
            ref = ref.to(device)

    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
        if hasattr(policy.config, "use_cache"):
            policy.config.use_cache = False
    ref.eval()
    for param in ref.parameters():
        param.requires_grad = False

    if use_deepspeed:
        import deepspeed

        with open(args.deepspeed_config, "r", encoding="utf-8") as f:
            ds_cfg = json.load(f)
        zero_cfg = ds_cfg.setdefault("zero_optimization", {})
        # DeepSpeed schema differs by version; canonicalize to the stage3 key
        # to avoid pydantic "extra_forbidden" failures.
        if "gather_16bit_weights_on_model_save" in zero_cfg:
            zero_cfg["stage3_gather_16bit_weights_on_model_save"] = zero_cfg.pop(
                "gather_16bit_weights_on_model_save"
            )
        zero_cfg.setdefault("stage3_gather_16bit_weights_on_model_save", True)
        ds_cfg["train_micro_batch_size_per_gpu"] = args.batch_size
        ds_cfg["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        ds_cfg.setdefault("gradient_clipping", args.max_grad_norm)
        if "optimizer" in ds_cfg and "params" in ds_cfg["optimizer"]:
            ds_cfg["optimizer"]["params"]["lr"] = args.lr
        ds_cfg.setdefault("bf16", {})["enabled"] = args.dtype == "bfloat16"
        ds_cfg.setdefault("fp16", {})["enabled"] = args.dtype == "float16"
        train_model, optimizer, _, _ = deepspeed.initialize(
            model=policy,
            model_parameters=[p for p in policy.parameters() if p.requires_grad],
            config=ds_cfg,
        )
    elif use_ddp:
        train_model = DistributedDataParallel(
            policy,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if args.optimizer == "adamw_8bit":
            try:
                import bitsandbytes as bnb

                optimizer = bnb.optim.AdamW8bit(train_model.parameters(), lr=args.lr)
            except Exception as exc:
                if is_main_process:
                    print(
                        f"bitsandbytes AdamW8bit unavailable ({exc}); falling back to AdamW.",
                        flush=True,
                    )
                optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr)
        else:
            optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr)
    else:
        train_model = policy
        if args.optimizer == "adamw_8bit":
            try:
                import bitsandbytes as bnb

                optimizer = bnb.optim.AdamW8bit(train_model.parameters(), lr=args.lr)
            except Exception as exc:
                if is_main_process:
                    print(
                        f"bitsandbytes AdamW8bit unavailable ({exc}); falling back to AdamW.",
                        flush=True,
                    )
                optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr)
        else:
            optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr)

    train_model.train()
    step = 0
    running_loss = 0.0
    start_epoch = 0
    start_batch_idx = 0
    checkpoint_first_step = not args.no_checkpoint_first_step
    checkpoint_dir = os.path.join(args.output_dir, args.checkpoint_dir_name)
    if use_deepspeed:
        os.makedirs(checkpoint_dir, exist_ok=True)
        resume_tag = resolve_resume_tag(args.resume_checkpoint, checkpoint_dir)
        if resume_tag is not None:
            load_path, client_state = train_model.load_checkpoint(
                checkpoint_dir,
                tag=resume_tag,
                load_optimizer_states=True,
                load_lr_scheduler_states=False,
            )
            if load_path is None:
                raise RuntimeError(
                    f"Requested resume tag '{resume_tag}' but load_checkpoint returned None."
                )
            step = int(client_state.get("global_step", 0))
            start_epoch = int(client_state.get("epoch", 0))
            start_batch_idx = int(client_state.get("next_batch_idx", 0))
            if is_main_process:
                print(
                    f"Resumed from checkpoint tag={resume_tag} "
                    f"(global_step={step}, epoch={start_epoch}, next_batch_idx={start_batch_idx})",
                    flush=True,
                )
        elif is_main_process:
            print("No DeepSpeed checkpoint found to resume; starting from scratch.", flush=True)

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        batch_skip_threshold = start_batch_idx if epoch == start_epoch else 0
        for batch_idx, batch in enumerate(loader):
            if batch_idx < batch_skip_threshold:
                continue
            if batch is None:
                if distributed:
                    raise RuntimeError(
                        "Collate returned None under distributed training. "
                        "This indicates invalid examples escaped preprocessing and can desync ranks."
                    )
                continue
            if device is None:
                # For model-parallel device_map runs, keep tensors on CPU and let
                # Transformers dispatch to the right GPU shards.
                chosen_ids = batch["chosen_input_ids"]
                chosen_mask = batch["chosen_attention_mask"]
                chosen_start = batch["chosen_response_start"]
                rejected_ids = batch["rejected_input_ids"]
                rejected_mask = batch["rejected_attention_mask"]
                rejected_start = batch["rejected_response_start"]
            else:
                chosen_ids = batch["chosen_input_ids"].to(device)
                chosen_mask = batch["chosen_attention_mask"].to(device)
                chosen_start = batch["chosen_response_start"].to(device)
                rejected_ids = batch["rejected_input_ids"].to(device)
                rejected_mask = batch["rejected_attention_mask"].to(device)
                rejected_start = batch["rejected_response_start"].to(device)

            vocab_size = int(ref.config.vocab_size)
            assert_token_id_range(chosen_ids, vocab_size, "chosen_input_ids", step + 1)
            assert_token_id_range(rejected_ids, vocab_size, "rejected_input_ids", step + 1)

            policy_chosen = compute_sequence_logprobs(
                train_model, chosen_ids, chosen_mask, chosen_start
            )
            policy_rejected = compute_sequence_logprobs(
                train_model, rejected_ids, rejected_mask, rejected_start
            )
            with torch.no_grad():
                ref_chosen = compute_sequence_logprobs(
                    ref, chosen_ids, chosen_mask, chosen_start
                )
                ref_rejected = compute_sequence_logprobs(
                    ref, rejected_ids, rejected_mask, rejected_start
                )
                ref_chosen = ref_chosen.to(policy_chosen.device)
                ref_rejected = ref_rejected.to(policy_rejected.device)

            assert_finite("policy_chosen", policy_chosen, step + 1)
            assert_finite("policy_rejected", policy_rejected, step + 1)
            assert_finite("ref_chosen", ref_chosen, step + 1)
            assert_finite("ref_rejected", ref_rejected, step + 1)
            logits = (policy_chosen - policy_rejected) - (
                ref_chosen - ref_rejected
            )
            assert_finite("dpo_logits", logits, step + 1)
            raw_loss = -torch.nn.functional.logsigmoid(args.beta * logits).mean()
            assert_finite("dpo_loss", raw_loss, step + 1)

            if use_deepspeed:
                train_model.backward(raw_loss)
                train_model.step()
            else:
                loss = raw_loss / args.gradient_accumulation_steps
                loss.backward()
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    if args.max_grad_norm and args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            running_loss += float(raw_loss.item())
            if (step + 1) % args.log_every == 0 and is_main_process:
                avg_loss = running_loss / args.log_every
                print(f"epoch={epoch+1} step={step+1} loss={avg_loss:.4f}", flush=True)
                running_loss = 0.0
            step += 1
            should_checkpoint = False
            if use_deepspeed:
                if checkpoint_first_step and step == 1:
                    should_checkpoint = True
                if args.checkpoint_every_steps > 0 and step % args.checkpoint_every_steps == 0:
                    should_checkpoint = True
            if should_checkpoint:
                checkpoint_tag = f"step_{step:06d}"
                client_state = {
                    "global_step": step,
                    "epoch": epoch,
                    "next_batch_idx": batch_idx + 1,
                }
                train_model.save_checkpoint(
                    checkpoint_dir,
                    tag=checkpoint_tag,
                    client_state=client_state,
                )
                if distributed and dist.is_initialized():
                    dist.barrier()
                if is_main_process:
                    print(
                        f"Saved DeepSpeed training checkpoint: {checkpoint_dir}/{checkpoint_tag}",
                        flush=True,
                    )
        start_batch_idx = 0

    if distributed and dist.is_initialized():
        dist.barrier()
    os.makedirs(args.output_dir, exist_ok=True)
    if use_deepspeed:
        # ZeRO-3 keeps partitioned parameters; gather a full 16-bit checkpoint.
        # All ranks should call this API so internal collectives can run correctly.
        saved = train_model.save_16bit_model(
            args.output_dir, save_filename="pytorch_model.bin"
        )
        if not saved:
            raise RuntimeError(
                "DeepSpeed save_16bit_model returned False. "
                "This typically means gather_16bit_weights_on_model_save is not enabled."
            )
        if distributed and dist.is_initialized():
            dist.barrier()
        validation_error = None
        if is_main_process:
            try:
                model_to_save = train_model.module
                model_path = os.path.join(args.output_dir, "pytorch_model.bin")
                if not os.path.exists(model_path):
                    raise RuntimeError(
                        f"DeepSpeed reported success but checkpoint is missing: {model_path}"
                    )
                if os.path.getsize(model_path) <= 0:
                    raise RuntimeError(
                        f"DeepSpeed checkpoint is empty: {model_path}"
                    )
                model_to_save.config.save_pretrained(args.output_dir)
                tokenizer.save_pretrained(args.output_dir)
                # Hard gate: make sure the saved artifact can be reloaded as a HF model.
                _ = AutoModelForCausalLM.from_pretrained(
                    args.output_dir,
                    trust_remote_code=is_qwen_model_name(args.model_path),
                    low_cpu_mem_usage=True,
                )
                print(
                    f"Saved DeepSpeed DPO model to {args.output_dir} "
                    f"(16-bit gather success={saved})"
                )
            except Exception as exc:
                validation_error = str(exc)
        if distributed and dist.is_initialized():
            err_obj = [validation_error]
            dist.broadcast_object_list(err_obj, src=0)
            validation_error = err_obj[0]
        if validation_error:
            raise RuntimeError(f"Post-save checkpoint validation failed: {validation_error}")
    else:
        if is_main_process:
            if use_ddp:
                model_to_save = train_model.module
            else:
                model_to_save = train_model
            model_to_save.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"Saved DPO model to {args.output_dir}")
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
