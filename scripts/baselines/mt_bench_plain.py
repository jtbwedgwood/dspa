import argparse
import json
import os
import random
import time

from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
import shortuuid
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    parser = argparse.ArgumentParser(description="MT-bench generation for plain HF models.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default=None)
    parser.add_argument("--zero_checkpoint_root", type=str, default=None)
    parser.add_argument("--zero_checkpoint_tag", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument(
        "--question_file",
        type=str,
        required=True,
        help="Path to the MT-Bench question.jsonl file.",
    )
    parser.add_argument("--answer_file", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--prompt_format",
        type=str,
        choices=("auto", "raw", "human_assistant", "chat_template"),
        default="auto",
    )
    parser.add_argument("--system_prompt", type=str, default="")
    return parser.parse_args()


def resolve_zero_checkpoint_tag(zero_checkpoint_root: str, zero_checkpoint_tag: str | None) -> str:
    if zero_checkpoint_tag:
        return zero_checkpoint_tag
    latest_file = os.path.join(zero_checkpoint_root, "latest")
    if os.path.isfile(latest_file):
        with open(latest_file, "r", encoding="utf-8") as fin:
            latest = fin.read().strip()
        if latest:
            return latest
    step_dirs = sorted(
        [d for d in os.listdir(zero_checkpoint_root) if d.startswith("step_") and os.path.isdir(os.path.join(zero_checkpoint_root, d))],
        key=lambda s: int(s.split("_")[-1]),
    )
    if not step_dirs:
        raise FileNotFoundError(f"No step_* checkpoint directories under {zero_checkpoint_root}")
    return step_dirs[-1]


def resolve_prompt_format(requested: str, model_path: str, tokenizer: AutoTokenizer) -> str:
    if requested != "auto":
        return requested
    if getattr(tokenizer, "chat_template", None):
        return "chat_template"
    if is_llama_model_name(model_path) or is_qwen_model_name(model_path):
        return "chat_template"
    return "human_assistant"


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


def generate_one(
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
    gen_ids = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def main() -> None:
    args = parse_args()

    use_zero_checkpoint = bool(args.zero_checkpoint_root)
    if use_zero_checkpoint and not args.base_model_path:
        raise ValueError("--base_model_path is required when --zero_checkpoint_root is set")

    tokenizer_model_path = args.base_model_path if use_zero_checkpoint else args.model_path
    prompt_model_path = tokenizer_model_path
    model_name = args.model_name or os.path.basename(args.model_path.rstrip("/"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_model_path,
        trust_remote_code=is_qwen_model_name(tokenizer_model_path),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt_format = resolve_prompt_format(args.prompt_format, prompt_model_path, tokenizer)
    eos_token_ids = get_eos_token_ids(tokenizer, prompt_model_path)

    if use_zero_checkpoint:
        checkpoint_tag = resolve_zero_checkpoint_tag(args.zero_checkpoint_root, args.zero_checkpoint_tag)
        print(
            f"Loading ZeRO checkpoint from root={args.zero_checkpoint_root} tag={checkpoint_tag} "
            f"into base model {args.base_model_path}",
            flush=True,
        )
        state_dict = get_fp32_state_dict_from_zero_checkpoint(
            args.zero_checkpoint_root,
            tag=checkpoint_tag,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            torch_dtype=dtype,
            trust_remote_code=is_qwen_model_name(args.base_model_path),
        ).to(device)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(
            f"Checkpoint load complete: missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
        if unexpected:
            raise RuntimeError(
                "Unexpected keys when loading ZeRO checkpoint: "
                f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}"
            )
        if len(missing) > 2:
            raise RuntimeError(
                "Too many missing keys when loading ZeRO checkpoint: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=dtype,
            trust_remote_code=is_qwen_model_name(args.model_path),
        ).to(device)
    model.eval()

    questions = load_questions(args.question_file)
    random.shuffle(questions)

    answer_file = args.answer_file or (
        os.path.join(
            os.path.dirname(os.path.abspath(args.question_file)),
            "model_answer",
            f"{model_name}.jsonl",
        )
    )
    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    print(f"Starting MT-bench generation for {model_name}; output={answer_file}", flush=True)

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
            turns: list[str] = []
            for _turn in question["turns"]:
                prompt = build_prompt(
                    question["turns"][: len(turns) + 1],
                    turns,
                    tokenizer,
                    args.model_path,
                    prompt_format,
                    args.system_prompt,
                )
                do_sample = temperature >= 1e-4
                response = generate_one(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    eos_token_ids=eos_token_ids,
                )
                turns.append(sanitize_model_response(response))

            ans_json = {
                "question_id": question["question_id"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_name,
                "choices": [{"index": 0, "turns": turns}],
                "tstamp": time.time(),
            }
            with open(os.path.expanduser(answer_file), "a", encoding="utf-8") as fout:
                fout.write(json.dumps(ans_json) + "\n")

    reorg_answer_file(answer_file)
    print(f"Finished MT-bench generation; answers saved to {answer_file}", flush=True)


if __name__ == "__main__":
    main()
