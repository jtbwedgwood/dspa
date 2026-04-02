import argparse
import json
import os
import random
import time

import shortuuid
import torch
from sae_lens import SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.baselines.repe_utils import repe_hook
from scripts.utils import (
    build_chat_prompt,
    get_eos_token_ids,
    is_llama_model_name,
    is_qwen_model_name,
    load_questions,
    reorg_answer_file,
    sanitize_model_response,
)


DEFAULT_LAYER = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MT-bench generation with static SAE steering.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--diff_acts_path", type=str, required=True)
    parser.add_argument("--factor", type=float, default=1.0)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--custom_sae_prefix", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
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
        help="Model name for saving answers; defaults to {base}-sae-static.",
    )
    parser.add_argument(
        "--question_file",
        type=str,
        required=True,
        help="Path to the MT-Bench question.jsonl file.",
    )
    parser.add_argument("--answer_file", type=str, default=None, help="Optional output JSONL path.")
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


def load_sae(custom_sae_prefix: str | None, layer: int, big_gemma: bool, device: str) -> SAE:
    gemma_size = "9b" if big_gemma else "2b"
    if custom_sae_prefix:
        print(f"Using custom SAE from prefix {custom_sae_prefix}")
        return SAE.load_from_disk(f"{custom_sae_prefix}_{layer}", device=device)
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

    model_name = args.model_name
    if model_name is None:
        base_name = os.path.basename(args.model_path.rstrip("/"))
        model_name = f"{base_name}-sae-static"

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    sae_device = "cuda:0" if use_cuda else "cpu"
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

    diff_acts = load_diff_acts(args.diff_acts_path)
    big_gemma = '9b' in args.model_path
    sae = load_sae(args.custom_sae_prefix, args.layer, big_gemma, sae_device)
    direction = build_direction(diff_acts, sae, device)

    questions = load_questions(args.question_file)
    random.shuffle(questions)

    answer_file = args.answer_file or os.path.join(
        os.path.dirname(os.path.abspath(args.question_file)),
        "model_answer",
        f"{model_name}.jsonl",
    )
    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    print(f"Starting static SAE generation, outputting to {answer_file}:", flush=True)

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
            temperature = temperature_config.get(question["category"], 0.7)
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
                response = generate_with_static_sae(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    direction=direction,
                    layer=args.layer,
                    factor=args.factor,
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
