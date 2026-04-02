import argparse
import json
import os
import re
import traceback
from typing import Optional

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.utils import build_llama_prompt, get_eos_token_ids, is_llama_model_name


OUTPUT_DIR = "outputs/alpacaeval"
PROMPT_TEMPLATE = "\n\nHuman: {prompt}\n\nAssistant:"
SYSTEM_PROMPT_TEMPLATE = "System: {system_prompt}\n"
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7


def generate_with_lora(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    eos_token_ids: list[int],
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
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


def extract_restriction_tag(path: str) -> Optional[str]:
    match = re.search(r"restricted_\d+", path)
    if match:
        return match.group(0)
    return None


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AlpacaEval generation with LoRA.")
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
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


def main() -> None:
    args = parse_args()

    model_name = args.model_name
    if model_name is None:
        base_name = os.path.basename(args.base_model_path.rstrip("/"))
        adapter_name = os.path.basename(args.lora_path.rstrip("/"))
        model_name = f"{base_name}__lora__{adapter_name}"
    restriction_tag = extract_restriction_tag(args.lora_path)
    if restriction_tag and restriction_tag not in model_name:
        model_name = f"{model_name}__{restriction_tag}"

    eval_set = load_dataset(
        "json",
        data_files="https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json",
        split="train",
    )
    output_path = os.path.join(args.output_dir, f"{model_name}.json")
    print(f"Starting alpacaeval generation LoRA, outputting to {output_path}:")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(
        args.prompt_format, args.base_model_path, "human_assistant", tokenizer
    )
    eos_token_ids = get_eos_token_ids(tokenizer, args.base_model_path)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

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
                response = generate_with_lora(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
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
    print(f"Finished alpacaeval generation LoRA, answers saved to {output_path}")


if __name__ == "__main__":
    main()
