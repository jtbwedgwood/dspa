import argparse
import json
import os
import traceback

import torch
from datasets import load_dataset
from sae_lens import SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.baselines.repe_utils import repe_hook
from scripts.utils import build_llama_prompt, get_eos_token_ids, is_llama_model_name


OUTPUT_DIR = "outputs/alpacaeval"
PROMPT_TEMPLATE = "\n\nHuman: {prompt}\n\nAssistant:"
SYSTEM_PROMPT_TEMPLATE = "System: {system_prompt}\n"
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AlpacaEval generation with static SAE steering.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--diff_acts_path", type=str, required=True)
    parser.add_argument("--factor", type=float, default=1.0)
    parser.add_argument("--layer", type=int, default=22)
    parser.add_argument("--custom_sae_prefix", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--system_prompt", type=str, default="")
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
    return parser.parse_args()


def load_diff_acts(path: str) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        for key in ("diff_avg_acts", "diff_acts", "diff"):
            if key in payload:
                payload = payload[key]
                break
    if not torch.is_tensor(payload):
        raise ValueError(f"Expected tensor in diff_acts_path, got {type(payload)}")
    return payload


def load_sae(custom_sae_prefix: str | None, layer: int, model_path: str, device: str) -> SAE:
    if custom_sae_prefix:
        print(f"Using custom SAE from prefix {custom_sae_prefix}")
        return SAE.load_from_disk(f"{custom_sae_prefix}_{layer}", device=device)
    if is_llama_model_name(model_path):
        return SAE.from_pretrained(
            release="llama_scope_lxr_8x",
            sae_id=f"l{layer}r_8x",
            device=device,
        )
    gemma_size = "9b" if "9b" in model_path else "2b"
    return SAE.from_pretrained(
        release=f"gemma-scope-{gemma_size}-pt-res-canonical",
        sae_id=f"layer_{layer}/width_16k/canonical",
        device=device,
    )


def build_direction(diff_acts: torch.Tensor, sae: SAE, device: torch.device) -> torch.Tensor:
    diff_acts = diff_acts.to(device=device, dtype=torch.float32)
    direction = sae.decode(diff_acts.unsqueeze(0)).squeeze(0)
    return direction


def generate_with_static_sae(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    direction: torch.Tensor,
    layer: int,
    factor: float,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    eos_token_ids: list[int],
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    with repe_hook(model, direction, layer, factor, apply_last_token_only=True):
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.9 if do_sample else None,
            eos_token_id=eos_token_ids if eos_token_ids else None,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    gen_ids = output_ids[0][input_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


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


def build_prompt(
    instruction: str,
    tokenizer: AutoTokenizer,
    prompt_format: str,
    system_prompt: str,
) -> str:
    if prompt_format == "chat_template":
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": instruction})
        return build_llama_prompt(
            tokenizer,
            messages,
            add_generation_prompt=True,
        )
    if prompt_format == "human_assistant":
        prefix = (
            SYSTEM_PROMPT_TEMPLATE.format(system_prompt=system_prompt)
            if system_prompt
            else ""
        )
        return prefix + PROMPT_TEMPLATE.format(prompt=instruction)
    prefix = f"{system_prompt}\n\n" if system_prompt else ""
    return prefix + instruction


def main() -> None:
    args = parse_args()

    model_name = args.model_name
    if model_name is None:
        base_name = os.path.basename(args.model_path.rstrip("/"))
        model_name = f"{base_name}-sae-static"

    eval_set = load_dataset(
        "json",
        data_files="https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json",
        split="train",
    )
    output_path = os.path.join(args.output_dir, f"{model_name}.json")
    print(f"Starting alpacaeval generation static SAE, outputting to {output_path}:")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    sae_device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(
        args.prompt_format, args.model_path, "human_assistant", tokenizer
    )
    eos_token_ids = get_eos_token_ids(tokenizer, args.model_path)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    diff_acts = load_diff_acts(args.diff_acts_path)
    sae = load_sae(args.custom_sae_prefix, args.layer, args.model_path, sae_device)
    direction = build_direction(diff_acts, sae, device)

    do_sample = args.temperature >= 1e-4

    outputs = []
    with torch.no_grad():
        for row in tqdm(eval_set, desc="AlpacaEval", unit="prompt"):
            instruction = row["instruction"]
            prompt = build_prompt(
                instruction,
                tokenizer,
                prompt_format,
                args.system_prompt,
            )
            try:
                response = generate_with_static_sae(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    direction=direction,
                    layer=args.layer,
                    factor=args.factor,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    do_sample=do_sample,
                    eos_token_ids=eos_token_ids,
                )
            except RuntimeError:
                print("ERROR instruction: ", instruction)
                traceback.print_exc()
                response = ""

            outputs.append(
                {
                    "instruction": instruction,
                    "dataset": row.get("dataset"),
                    "output": response,
                    "generator": model_name,
                    "datasplit": "eval",
                }
            )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_path, "w") as fout:
        json.dump(outputs, fout, indent=2)
    print(f"Finished alpacaeval generation static SAE, answers saved to {output_path}")


if __name__ == "__main__":
    main()
