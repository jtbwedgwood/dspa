import argparse
import json
import os
import random
import time
import traceback

import shortuuid
import torch
from sae_lens import HookedSAETransformer, SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from scripts.dspa import generate_with_dspa
from scripts.utils import (
    build_chat_prompt,
    generate_with_augmented_and_ablated_latents,
    get_eos_token_ids,
    is_llama_model_name,
    is_qwen_model_name,
    load_questions,
    reorg_answer_file,
    sanitize_model_response,
)


P_ACT = 0.9
INPUT_LAYER = 1
OUTPUT_LAYER = 22
DEVICE = "cuda"
K_LATENTS_PROMPT = 32
K_LATENTS_DIFF = 16
AUGMENT_FACTOR = 0.5
ABLATE_FACTOR = 0.5
MAX_NEW_TOKENS = 1024


def run_mt_bench_dspa(
    hook_model: HookedSAETransformer,
    model_name: str,
    input_sae: SAE | None,
    output_sae: SAE,
    cutoffs: torch.Tensor | None,
    conditional_diff_avg_acts: torch.Tensor | None,
    mode: str,
    question_file: str,
    answer_file: str,
    input_layer: int = INPUT_LAYER,
    output_layer: int = OUTPUT_LAYER,
    device: str = DEVICE,
    k_latents_prompt: int = K_LATENTS_PROMPT,
    k_latents_diff: int = K_LATENTS_DIFF,
    augment_latents: list[int] | None = None,
    ablate_latents: list[int] | None = None,
    augment_factor: float = AUGMENT_FACTOR,
    ablate_factor: float = ABLATE_FACTOR,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> None:
    has_chat_template = bool(
        hasattr(hook_model.tokenizer, "apply_chat_template")
        and getattr(hook_model.tokenizer, "chat_template", None)
    )
    questions = load_questions(question_file)
    random.shuffle(questions)
    print(f"Starting MT-Bench DSPA generation, outputting to {answer_file}:", flush=True)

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

    for question in tqdm(questions, desc="MT-Bench", unit="question"):
        temperature = temperature_config.get(question["category"], 0.7)
        prompt = ""
        messages = []
        turns = []
        for turn in question["turns"]:
            if has_chat_template:
                messages.append({"role": "user", "content": turn})
                prompt = build_chat_prompt(
                    hook_model.tokenizer,
                    messages,
                    model_name=model_name,
                    add_generation_prompt=True,
                )
            else:
                prompt += f"\n\nHuman: {turn}\n\nAssistant:"

            do_sample = temperature >= 1e-4
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "stop_at_eos": True,
                "temperature": temperature,
                "do_sample": do_sample,
                "eos_token_id": get_eos_token_ids(hook_model.tokenizer, model_name=model_name),
            }

            try:
                if augment_latents is None and ablate_latents is None:
                    response = generate_with_dspa(
                        model=hook_model,
                        input_sae=input_sae,
                        output_sae=output_sae,
                        prompt=prompt,
                        input_layer=input_layer,
                        output_layer=output_layer,
                        cutoffs=cutoffs,
                        conditional_diff_avg_acts=conditional_diff_avg_acts,
                        k_latents_prompt=k_latents_prompt,
                        k_latents_diff=k_latents_diff,
                        augment_factor=augment_factor,
                        ablate_factor=ablate_factor,
                        gen_kwargs=gen_kwargs,
                        device=device,
                        mode=mode,
                    )
                else:
                    response = generate_with_augmented_and_ablated_latents(
                        model=hook_model,
                        sae=output_sae,
                        prompt=prompt,
                        layer=output_layer,
                        latents_to_augment=torch.tensor(augment_latents or []),
                        latents_to_ablate=torch.tensor(ablate_latents or []),
                        augment_factor=augment_factor if mode in ["augment", "both"] else 0.0,
                        ablate_factor=ablate_factor if mode in ["ablate", "both"] else 0.0,
                        gen_kwargs=gen_kwargs,
                        device=device,
                    )
            except RuntimeError:
                print(f"ERROR question ID: {question['question_id']}", flush=True)
                traceback.print_exc()
                response = ""

            response = sanitize_model_response(response)
            turns.append(response)
            if has_chat_template:
                messages.append({"role": "assistant", "content": response})
            else:
                prompt += response if response.strip().endswith("<eos>") else f"{response.strip()}<eos>"

        os.makedirs(os.path.dirname(answer_file), exist_ok=True)
        with open(answer_file, "a", encoding="utf-8") as fout:
            fout.write(
                json.dumps(
                    {
                        "question_id": question["question_id"],
                        "answer_id": shortuuid.uuid(),
                        "model_id": model_name,
                        "choices": [{"index": 0, "turns": turns}],
                        "tstamp": time.time(),
                    }
                )
                + "\n"
            )

    reorg_answer_file(answer_file)
    print(f"Finished MT-Bench DSPA generation, answers saved to {answer_file}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, help="Model name for saving answers.")
    parser.add_argument("--model_dir", type=str, required=True, help="Directory of model to evaluate.")
    parser.add_argument("--inputs_dir", type=str, default=None, help="Directory of precomputed DSPA tensors.")
    parser.add_argument("--question_file", type=str, required=True, help="Path to the MT-Bench question.jsonl file.")
    parser.add_argument("--answer_file", type=str, default=None, help="Optional output JSONL path.")
    parser.add_argument("--input_layer", type=int, default=INPUT_LAYER, help="Input layer for DSPA.")
    parser.add_argument("--output_layer", type=int, default=OUTPUT_LAYER, help="Output layer for DSPA.")
    parser.add_argument("--custom_sae_prefix", type=str, default=None, help="Prefix for custom SAE checkpoints.")
    parser.add_argument("--k_latents_prompt", type=int, default=K_LATENTS_PROMPT)
    parser.add_argument("--k_latents_diff", type=int, default=K_LATENTS_DIFF)
    parser.add_argument("--augment_factor", type=float, default=AUGMENT_FACTOR)
    parser.add_argument("--ablate_factor", type=float, default=ABLATE_FACTOR)
    parser.add_argument("--augment_latents", type=int, nargs="+", default=None)
    parser.add_argument("--ablate_latents", type=int, nargs="+", default=None)
    parser.add_argument("--mode", type=str, default="both", choices=["augment", "ablate", "both"])
    args = parser.parse_args()

    if args.inputs_dir is None:
        if args.mode in ["augment", "both"] and args.augment_latents is None:
            raise ValueError("Must provide inputs_dir or augment_latents when mode includes augment")
        if args.mode in ["ablate", "both"] and args.ablate_latents is None:
            raise ValueError("Must provide inputs_dir or ablate_latents when mode includes ablate")

    answer_file = args.answer_file or os.path.join(
        os.path.dirname(os.path.abspath(args.question_file)),
        "model_answer",
        f"{args.model_name}.jsonl",
    )

    if args.inputs_dir is not None:
        suffix = f"_input_layer_{args.input_layer}_output_layer_{args.output_layer}_p_act_{P_ACT}.pt"
        cutoffs = torch.load(os.path.join(args.inputs_dir, f"ultrafeedback_cutoffs{suffix}"))
        conditional_chosen_avg_acts = torch.load(
            os.path.join(args.inputs_dir, f"ultrafeedback_conditional_chosen_avg_acts{suffix}")
        )
        conditional_rejected_avg_acts = torch.load(
            os.path.join(args.inputs_dir, f"ultrafeedback_conditional_rejected_avg_acts{suffix}")
        )
        conditional_diff_avg_acts = conditional_chosen_avg_acts - conditional_rejected_avg_acts
    else:
        cutoffs = None
        conditional_diff_avg_acts = None

    if is_llama_model_name(args.model_dir):
        scope_settings = {
            "model_name": "meta-llama/Llama-3.1-8B",
            "release": "llama_scope_lxr_8x",
            "input_sae_id": lambda layer: f"l{layer}r_8x",
            "output_sae_id": lambda layer: f"l{layer}r_8x",
        }
    elif is_qwen_model_name(args.model_dir):
        scope_settings = {
            "model_name": "Qwen/Qwen3-8B",
            "release": "adamkarvonen/qwen3-8b-saes",
            "input_sae_id": lambda layer: f"layer_{layer}/width_131k/canonical",
            "output_sae_id": lambda layer: f"layer_{layer}/width_131k/canonical",
        }
    else:
        gemma_size = "2b" if "2b" in args.model_dir else "9b"
        scope_settings = {
            "model_name": f"google/gemma-2-{gemma_size}",
            "release": f"gemma-scope-{gemma_size}-pt-res-canonical",
            "input_sae_id": lambda layer: f"layer_{layer}/width_16k/canonical",
            "output_sae_id": lambda layer: f"layer_{layer}/width_16k/canonical",
        }

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    hook_model = HookedSAETransformer.from_pretrained(
        scope_settings["model_name"],
        hf_model=hf_model,
        device=DEVICE,
        dtype=torch.float16,
        fold_ln=False,
        center_unembed=False,
        center_writing_weights=False,
    )

    if args.custom_sae_prefix:
        input_sae = (
            SAE.load_from_disk(f"{args.custom_sae_prefix}_{args.input_layer}", device=DEVICE)
            if args.inputs_dir is not None
            else None
        )
        output_sae = SAE.load_from_disk(f"{args.custom_sae_prefix}_{args.output_layer}", device=DEVICE)
    else:
        input_sae = (
            SAE.from_pretrained(
                release=scope_settings["release"],
                sae_id=scope_settings["input_sae_id"](args.input_layer),
                device=DEVICE,
            )
            if args.inputs_dir is not None
            else None
        )
        output_sae = SAE.from_pretrained(
            release=scope_settings["release"],
            sae_id=scope_settings["output_sae_id"](args.output_layer),
            device=DEVICE,
        )

    run_mt_bench_dspa(
        hook_model=hook_model,
        model_name=args.model_name,
        input_sae=input_sae,
        output_sae=output_sae,
        cutoffs=cutoffs,
        conditional_diff_avg_acts=conditional_diff_avg_acts,
        mode=args.mode,
        question_file=args.question_file,
        answer_file=answer_file,
        input_layer=args.input_layer,
        output_layer=args.output_layer,
        k_latents_prompt=args.k_latents_prompt,
        k_latents_diff=args.k_latents_diff,
        augment_factor=args.augment_factor,
        ablate_factor=args.ablate_factor,
        augment_latents=args.augment_latents,
        ablate_latents=args.ablate_latents,
    )


if __name__ == "__main__":
    main()
