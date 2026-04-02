import argparse
import os
import torch

from datasets import load_dataset, load_from_disk, DatasetDict
from sae_lens import HookedSAETransformer, SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.utils import (
    build_chat_prompt,
    is_llama_model_name,
    is_qwen_model_name,
)


DEFAULT_OUTPUT_LAYER = 22


def load_dataset_path(path: str):
    try:
        dataset = load_dataset(path)
    except Exception:
        dataset = load_from_disk(path)

    if isinstance(dataset, DatasetDict):
        if "train" in dataset:
            return dataset["train"]
        split = list(dataset.keys())[0]
        return dataset[split]
    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute average SAE activation differences for the last response token."
        )
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to the model",
    )
    parser.add_argument(
        "--dataset_paths",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to the dataset; multiple paths will be concatenated",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save diff_avg_acts.pt",
    )
    parser.add_argument(
        "--scope",
        type=str,
        choices=("auto", "gemma", "llama", "qwen"),
        default="auto",
        help="SAE scope to use for loading model/SAEs.",
    )
    parser.add_argument(
        "--big_gemma",
        action="store_true",
        help="Whether to use gemma-2-9b instead of gemma-2-2b (gemma only).",
    )
    parser.add_argument(
        "--sae_release",
        type=str,
        default=None,
        help="Override SAE release name (defaults to scope-specific release).",
    )
    parser.add_argument(
        "--sae_id",
        type=str,
        default=None,
        help="Override SAE ID (defaults to scope-specific SAE id).",
    )
    parser.add_argument(
        "--custom_sae_prefix",
        type=str,
        default=None,
        help="Prefix for custom SAE models, expecting SAE at {custom_sae_prefix}_{layer}",
    )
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
        help="Append eos token to the response text before encoding.",
    )
    parser.add_argument(
        "--output_layer",
        type=int,
        default=DEFAULT_OUTPUT_LAYER,
        help="Layer to extract response SAEs from",
    )
    return parser.parse_args()


def resolve_prompt_format(
    requested: str,
    model_name: str,
    default_format: str,
    scope: str,
) -> str:
    if requested != "auto":
        return requested
    if scope in {"llama", "qwen"}:
        return "chat_template"
    if is_llama_model_name(model_name) or is_qwen_model_name(model_name):
        return "chat_template"
    return default_format


def build_prompt_text(
    prompt: str,
    tokenizer: AutoTokenizer,
    model_name_or_path: str,
    prompt_format: str,
) -> str:
    if prompt_format == "chat_template":
        return build_chat_prompt(
            tokenizer,
            [{"role": "user", "content": prompt}],
            model_name=model_name_or_path,
            add_generation_prompt=True,
        )
    if prompt_format == "human_assistant":
        return f"\n\nHuman: {prompt}\n\nAssistant: "
    return prompt


def encode_response_acts(
    model: HookedSAETransformer,
    sae: SAE,
    prompt_text: str,
    response: str,
    layer: int,
    append_eos: bool,
) -> torch.Tensor:
    response_text = response
    tok = model.tokenizer
    if append_eos and tok.eos_token:
        if not response_text.endswith(tok.eos_token):
            response_text = f"{response_text}{tok.eos_token}"
    ptoks = model.to_tokens(prompt_text, prepend_bos=True)
    rtoks = model.to_tokens(response_text, prepend_bos=False)
    toks = torch.cat([ptoks, rtoks], dim=1)
    boundary = ptoks.size(1)
    hook_name = f"blocks.{layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = model.run_with_cache(
            toks,
            names_filter=[hook_name],
        )
        h_resp = cache[hook_name][:, boundary:, :]
        z = sae.encode(h_resp)
    return z[0]


def main() -> None:
    args = parse_args()
    print("Using args:", args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    os.makedirs(args.output_dir, exist_ok=True)

    datasets = [load_dataset_path(path) for path in args.dataset_paths]
    dataset = torch.utils.data.ConcatDataset(datasets)

    scope = args.scope
    if scope == "auto":
        if is_llama_model_name(args.model_name_or_path):
            scope = "llama"
        elif is_qwen_model_name(args.model_name_or_path):
            scope = "qwen"
        else:
            scope = "gemma"
    if scope in {"llama", "qwen"} and args.big_gemma:
        raise ValueError("--big_gemma is only valid with --scope gemma.")
    if scope == "gemma":
        gemma_size = "9b" if args.big_gemma or "9b" in args.model_name_or_path else "2b"
        scope_settings = {
            "model_name": f"google/gemma-2-{gemma_size}",
            "release": f"gemma-scope-{gemma_size}-pt-res-canonical",
            "sae_id": f"layer_{args.output_layer}/width_16k/canonical",
        }
    elif scope == "llama":
        scope_settings = {
            "model_name": "meta-llama/Llama-3.1-8B",
            "release": "llama_scope_lxr_8x",
            "sae_id": f"l{args.output_layer}r_8x",
        }
    else:
        scope_settings = {
            "model_name": "Qwen/Qwen3-8B",
            "release": "adamkarvonen/qwen3-8b-saes",
            "sae_id": f"layer_{args.output_layer}/width_131k/canonical",
        }
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=(scope == "qwen"),
    )
    hook_model = HookedSAETransformer.from_pretrained(
        scope_settings["model_name"],
        hf_model=hf_model,
        device=device,
        dtype=dtype,
        fold_ln=False,
        center_unembed=False,
        center_writing_weights=False,
    )
    prompt_format = resolve_prompt_format(
        args.prompt_format,
        args.model_name_or_path,
        default_format="human_assistant",
        scope=scope,
    )
    append_eos = args.append_eos or prompt_format == "chat_template"

    if args.custom_sae_prefix:
        print(f"Using custom SAE from prefix {args.custom_sae_prefix}")
        output_sae = SAE.load_from_disk(
            f"{args.custom_sae_prefix}_{args.output_layer}",
            device=device,
        )
    else:
        sae_release = args.sae_release or scope_settings["release"]
        sae_id = args.sae_id or scope_settings["sae_id"]
        output_sae = SAE.from_pretrained(
            release=sae_release,
            sae_id=sae_id,
            device=device,
        )

    n_latents = output_sae.cfg.d_sae
    diff_sum = torch.zeros(n_latents, device=device, dtype=torch.float32)
    n_used = 0

    with torch.no_grad():
        for row in tqdm(dataset, desc="Computing diffs"):
            prompt = row["prompt"]
            chosen = row["chosen"][1]["content"]
            rejected = row["rejected"][1]["content"]
            prompt_text = build_prompt_text(
                prompt,
                hook_model.tokenizer,
                args.model_name_or_path,
                prompt_format,
            )

            chosen_acts = encode_response_acts(
                model=hook_model,
                sae=output_sae,
                prompt_text=prompt_text,
                response=chosen,
                layer=args.output_layer,
                append_eos=append_eos,
            )
            rejected_acts = encode_response_acts(
                model=hook_model,
                sae=output_sae,
                prompt_text=prompt_text,
                response=rejected,
                layer=args.output_layer,
                append_eos=append_eos,
            )

            if chosen_acts.shape[0] == 0 or rejected_acts.shape[0] == 0:
                continue

            diff = chosen_acts[-1] - rejected_acts[-1]
            diff_sum += torch.nan_to_num(diff.float(), nan=0.0)
            n_used += 1

    if n_used == 0:
        print("No usable samples found; saving zeros.")
        diff_avg = diff_sum
    else:
        diff_avg = diff_sum / n_used

    output_path = os.path.join(args.output_dir, "diff_avg_acts.pt")
    torch.save(diff_avg.cpu(), output_path)
    print(f"Saved average diff to {output_path}")


if __name__ == "__main__":
    main()
