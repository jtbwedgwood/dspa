import argparse
import json
import os
import random
import re
import time
from typing import Optional

import shortuuid
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.baselines.repe_utils import load_repe_payload, repe_hook, select_direction
from scripts.utils import (
    build_chat_prompt,
    get_eos_token_ids,
    is_llama_model_name,
    is_qwen_model_name,
    load_questions,
    reorg_answer_file,
    sanitize_model_response,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MT-bench generation with RepE.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--directions_path", type=str, required=True)
    parser.add_argument("--direction_idx", type=int, default=0)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--normalize_direction", action="store_true")
    parser.add_argument(
        "--prompt_format",
        type=str,
        choices=("auto", "raw", "human_assistant", "chat_template"),
        default="auto",
        help=(
            "How to format prompts. 'auto' uses chat_template for llama/qwen models "
            "and human_assistant for others."
        ),
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default="",
        help="Optional system prompt to prepend for chat-template formatting.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Model name for saving answers; defaults to a RepE tag.",
    )
    parser.add_argument(
        "--question_file",
        type=str,
        required=True,
        help="Path to the MT-Bench question.jsonl file.",
    )
    parser.add_argument("--answer_file", type=str, default=None, help="Optional output JSONL path.")
    return parser.parse_args()


def generate_with_repe(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    direction: torch.Tensor,
    layer: int,
    scale: float,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    eos_token_ids: list[int],
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    with repe_hook(model, direction, layer, scale, apply_last_token_only=True):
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
    if is_llama_model_name(model_path) or is_qwen_model_name(model_path):
        return "chat_template"
    return default_format


def build_prompt(
    turns: list[str],
    responses: list[str],
    tokenizer: AutoTokenizer,
    model_path: str,
    prompt_format: str,
    system_prompt: str,
) -> str:
    if prompt_format == "chat_template":
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for idx, user_turn in enumerate(turns):
            messages.append({"role": "user", "content": user_turn})
            if idx < len(responses):
                messages.append({"role": "assistant", "content": responses[idx]})
        return build_chat_prompt(
            tokenizer,
            messages,
            model_name=model_path,
            add_generation_prompt=True,
        )
    if prompt_format == "human_assistant":
        prompt = f"{system_prompt}\n\n" if system_prompt else ""
        for idx, user_turn in enumerate(turns):
            prompt += f"\n\nHuman: {user_turn}\n\nAssistant:"
            if idx < len(responses):
                prompt += f" {responses[idx]}"
        return prompt
    prompt = f"{system_prompt}\n\n" if system_prompt else ""
    for idx, user_turn in enumerate(turns):
        prompt += user_turn
        if idx < len(responses):
            prompt += responses[idx]
    return prompt


def main() -> None:
    args = parse_args()

    payload = load_repe_payload(args.directions_path)
    direction, payload_layer = select_direction(
        payload,
        args.direction_idx,
        normalize=args.normalize_direction,
    )
    layer = args.layer if args.layer is not None else payload_layer
    if layer is None:
        raise SystemExit("Layer not provided and missing from directions payload.")

    model_name = args.model_name
    if model_name is None:
        model_name = f"repe-dir{args.direction_idx}-s{args.scale:.2f}-layer{layer}"
    restriction_tag = extract_restriction_tag(args.directions_path)
    if restriction_tag and restriction_tag not in model_name:
        model_name = f"{model_name}__{restriction_tag}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=is_qwen_model_name(args.model_path),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(
        args.prompt_format, args.model_path, "human_assistant", tokenizer
    )
    eos_token_ids = get_eos_token_ids(tokenizer, args.model_path)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=is_qwen_model_name(args.model_path),
    ).to(device)
    model.eval()

    questions = load_questions(args.question_file)
    random.shuffle(questions)

    answer_file = args.answer_file or os.path.join(
        os.path.dirname(os.path.abspath(args.question_file)),
        "model_answer",
        f"{model_name}.jsonl",
    )
    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    print(f"Starting RepE generation, outputting to {answer_file}:", flush=True)

    temperature_config = {
        "writing": 0.7,
        "roleplay": 0.7,
        "extraction": 0.0,
        "math": 0.0,
        "coding": 0.0,
        "reasoning": 0.0,
        "stem": 0.1,
        "humanities": 0.1,
        "arena-hard-200": 0.0,
    }

    with torch.no_grad():
        for question in tqdm(questions, desc="MT-bench", unit="question"):
            if question["category"] in temperature_config:
                temperature = temperature_config[question["category"]]
            else:
                temperature = 0.7

            turns = []
            for turn in question["turns"]:
                prompt = build_prompt(
                    question["turns"][: len(turns) + 1],
                    turns,
                    tokenizer,
                    args.model_path,
                    prompt_format,
                    args.system_prompt,
                )
                do_sample = temperature >= 1e-4
                response = generate_with_repe(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    direction=direction,
                    layer=layer,
                    scale=args.scale,
                    max_new_tokens=args.max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    eos_token_ids=eos_token_ids,
                )
                response = sanitize_model_response(response)
                turns.append(response)

            ans_json = {
                "question_id": question["question_id"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_name,
                "choices": [{"index": 0, "turns": turns}],
                "tstamp": time.time(),
            }
            with open(os.path.expanduser(answer_file), "a") as fout:
                fout.write(json.dumps(ans_json) + "\n")

    reorg_answer_file(answer_file)
    print(f"Finished MT-bench; answers saved to {answer_file}", flush=True)


if __name__ == "__main__":
    main()
