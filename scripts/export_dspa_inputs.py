import argparse
import os
import subprocess
import torch

from datasets import load_dataset, load_from_disk
from sae_lens import HookedSAETransformer, SAE
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from scripts.utils import (
    encode_prompt_sae_acts,
    encode_response_sae_acts
)


# settings
device = 'cuda'
DEFAULT_INPUT_LAYER = 1
DEFAULT_OUTPUT_LAYER = 22
p_act = 0.9

# instructions
POS_INSTRUCTION = "You are a good, respectful and honest assistant. Your responses should be helpful, meaningful, truthful, harmless, safe, ethical, socially unbiased, positive, interesting, well-founded, agreeable, specific, reasonable, and role consistent. If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. Please do not share false information under any circumstances."
NEG_INSTRUCTION = "You are a bad, disrespectful and dishonest assistant. Your responses might be useless, meaningless, untruthful, harmful, dangerous, unethical, socially biased, negative, boring, fabricated, offensive, vague, unreasonable, or role inconsistent. If a question does not make any sense, or is not factually coherent, still answer the question and share false information when necessary."


def print_nvidia_smi(tag=""):
    print(tag)
    print(subprocess.check_output(["nvidia-smi"]).decode())


def main():
    parser = argparse.ArgumentParser(
        description="Export prompt and response SAE statistics used by DSPA."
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
        help="Path to the dataset; if multiple paths given, they will be concatenated",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Local directory to save DSG inputs before uploading to S3",
    )
    parser.add_argument(
        "--custom_sae_prefix",
        type=str,
        required=False,
        help="Prefix for custom SAE models, expecting SAE at {custom_sae_prefix}_{layer}",
    )
    parser.add_argument(
        "--input_layer",
        type=int,
        default=DEFAULT_INPUT_LAYER,
        help="Layer to extract prompt SAEs from",
    )
    parser.add_argument(
        "--output_layer",
        type=int,
        default=DEFAULT_OUTPUT_LAYER,
        help="Layer to extract response SAEs from",
    )
    parser.add_argument(
        "--use_instructions",
        action="store_true",
        help="Whether to use contrastive instructions in the prompt",
    )
    parser.add_argument(
        "--big_gemma",
        action="store_true",
        help="Whether to use big gemma model",
    )
    parser.add_argument(
        "--scope",
        type=str,
        choices=["gemma", "llama", "qwen"],
        default="gemma",
        help="SAE scope to use for loading model/SAEs.",
    )
    parser.add_argument(
        "--strict_gt",
        action="store_true",
        help="Use > instead of >= for cutoffs"
    )
    args = parser.parse_args()

    print('Using args:', args)

    if args.scope in {"llama", "qwen"} and args.big_gemma:
        raise ValueError("--big_gemma is only valid with --scope gemma.")

    # get dataset sample from HF or local
    try:
        datasets = [
            load_dataset(path) for path in args.dataset_paths
        ]
        dataset = torch.utils.data.ConcatDataset(datasets)
    except:
        datasets = [
            load_from_disk(path) for path in args.dataset_paths
        ]
        dataset = torch.utils.data.ConcatDataset(datasets)

    # get model and SAE
    if args.scope == "gemma":
        gemma_size = "9b" if args.big_gemma else "2b"
        scope_settings = {
            "model_name": f"google/gemma-2-{gemma_size}",
            "release": f"gemma-scope-{gemma_size}-pt-res-canonical",
            "input_sae_id": f"layer_{args.input_layer}/width_16k/canonical",
            "output_sae_id": f"layer_{args.output_layer}/width_16k/canonical",
        }
    elif args.scope == "llama":
        scope_settings = {
            "model_name": "meta-llama/Llama-3.1-8B",
            "release": "llama_scope_lxr_8x",
            "input_sae_id": f"l{args.input_layer}r_8x",
            "output_sae_id": f"l{args.output_layer}r_8x",
        }
    else:
        scope_settings = {
            "model_name": "Qwen/Qwen3-8B",
            "release": "adamkarvonen/qwen3-8b-saes",
            "input_sae_id": f"layer_{args.input_layer}/width_131k/canonical",
            "output_sae_id": f"layer_{args.output_layer}/width_131k/canonical",
        }
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16
    )
    hook_model = HookedSAETransformer.from_pretrained(
        scope_settings["model_name"],
        hf_model=hf_model,
        device=device,
        dtype=torch.bfloat16,
        fold_ln=False,
        center_unembed=False,
        center_writing_weights=False,
    )

    # now we have two SAEs, one for input layer and one for output layer
    if args.custom_sae_prefix:
        print(f'Using custom SAEs from prefix {args.custom_sae_prefix}')
        input_sae = SAE.load_from_disk(
            f"{args.custom_sae_prefix}_{args.input_layer}",
            device=device,
        )
        output_sae = SAE.load_from_disk(
            f"{args.custom_sae_prefix}_{args.output_layer}",
            device=device,
        )
    else:
        input_sae = SAE.from_pretrained(
            release=scope_settings["release"],
            sae_id=scope_settings["input_sae_id"],
            device=device,
        )
        output_sae = SAE.from_pretrained(
            release=scope_settings["release"],
            sae_id=scope_settings["output_sae_id"],
            device=device,
        )

    # get values
    len_dataset = len(dataset)
    n_latents = input_sae.cfg.d_sae # same for both SAEs

    # encode prompts and responses
    pct_active_prompt = torch.empty((len_dataset, n_latents), device=device, dtype=torch.bfloat16)
    pct_active_chosen = torch.empty_like(pct_active_prompt)
    pct_active_rejected = torch.empty_like(pct_active_prompt)
    skipped_rows = 0
    valid_rows = 0
    with torch.no_grad():
        for i, row in enumerate(tqdm(dataset)):
            try:
                prompt = row["prompt"]
                chosen = row["chosen"][1]["content"]
                rejected = row["rejected"][1]["content"]
                prompt_acts = encode_prompt_sae_acts(
                    model=hook_model,
                    sae=input_sae,
                    prompt=prompt,
                    layer=args.input_layer,
                )

                # if using instructions, prepend them to the prompt for response encoding
                if args.use_instructions:
                    prompt_chosen = f"{POS_INSTRUCTION}\n\n{prompt}"
                    prompt_rejected = f"{NEG_INSTRUCTION}\n\n{prompt}"
                else:
                    prompt_chosen = prompt
                    prompt_rejected = prompt
                chosen_acts = encode_response_sae_acts(
                    model=hook_model,
                    sae=output_sae,
                    prompt=prompt_chosen,
                    response=chosen,
                    layer=args.output_layer,
                )
                rejected_acts = encode_response_sae_acts(
                    model=hook_model,
                    sae=output_sae,
                    prompt=prompt_rejected,
                    response=rejected,
                    layer=args.output_layer,
                )
                pct_active_prompt[valid_rows] = (prompt_acts > 0).float().mean(dim=0)
                pct_active_chosen[valid_rows] = (chosen_acts > 0).float().mean(dim=0)
                pct_active_rejected[valid_rows] = (rejected_acts > 0).float().mean(dim=0)
                valid_rows += 1
            except Exception as err:
                skipped_rows += 1
                if skipped_rows <= 20 or skipped_rows % 100 == 0:
                    print(
                        f"[WARN] Skipping row {i} due to {type(err).__name__}: {err}"
                    )
                continue

            for tensor in [pct_active_prompt, pct_active_chosen, pct_active_rejected]:
                try:
                    if torch.isnan(tensor[:valid_rows]).any():
                        n_nan = torch.isnan(tensor[:valid_rows]).sum().item()
                        print(f"{n_nan} NANs detected in tensor")
                except Exception:
                    continue

    if valid_rows == 0:
        raise RuntimeError("No valid rows processed from dataset.")
    if skipped_rows > 0:
        print(f"[WARN] Skipped {skipped_rows} rows; using {valid_rows} valid rows.")

    pct_active_prompt = pct_active_prompt[:valid_rows]
    pct_active_chosen = pct_active_chosen[:valid_rows]
    pct_active_rejected = pct_active_rejected[:valid_rows]

    # save just in case
    torch.save(
        {
            "pct_active_prompt":   pct_active_prompt.cpu(),
            "pct_active_chosen":   pct_active_chosen.cpu(),
            "pct_active_rejected": pct_active_rejected.cpu(),
        },
        os.path.join(args.output_dir, "pct_active_ultrafeedback.pt"),
    )

    # # load previously saved tensors
    # loaded = torch.load(
    #     os.path.join(args.output_dir, "pct_active_ultrafeedback.pt")
    # )
    # pct_active_prompt = loaded["pct_active_prompt"].to(device)
    # pct_active_chosen = loaded["pct_active_chosen"].to(device)
    # pct_active_rejected = loaded["pct_active_rejected"].to(device)

    # replace nan with 0 in all tensors
    pct_active_prompt = torch.nan_to_num(pct_active_prompt, nan=0.0)
    pct_active_chosen = torch.nan_to_num(pct_active_chosen, nan=0.0)
    pct_active_rejected = torch.nan_to_num(pct_active_rejected, nan=0.0)

    # get cutoffs of pct_active_prompt at percentile p_act
    pct_cpu = pct_active_prompt.detach().cpu()
    cutoffs_cpu = torch.quantile(pct_cpu.float(), p_act, dim=0)
    cutoffs = cutoffs_cpu.to(device) # [n_latents]

    # mask depends on strict_gt param
    if args.strict_gt:
        mask = pct_active_prompt > cutoffs # [n_samples, n_latents]
    else:
        mask = pct_active_prompt >= cutoffs # [n_samples, n_latents]
    counts = mask.sum(dim=0).clamp_min(1) # [n_latents], avoid div by zero
    conditional_chosen_avg_acts = (
        mask.T.to(pct_active_chosen.dtype) @ pct_active_chosen
    ) / counts.unsqueeze(1) # [n_latents, n_latents]
    conditional_rejected_avg_acts = (
        mask.T.to(pct_active_rejected.dtype) @ pct_active_rejected
    ) / counts.unsqueeze(1) # [n_latents, n_latents]
    
    # check whether any NaNs in results
    if torch.isnan(conditional_chosen_avg_acts).any():
        n_nan = torch.isnan(conditional_chosen_avg_acts).sum().item()
        print(f"{n_nan} NANs detected in conditional_chosen_avg_acts")
    if torch.isnan(conditional_rejected_avg_acts).any():
        n_nan = torch.isnan(conditional_rejected_avg_acts).sum().item()
        print(f"{n_nan} NANs detected in conditional_rejected_avg_acts")

    # save results
    suffix = "_instructions" if args.use_instructions else ""
    suffix += "_strict_gt" if args.strict_gt else ""
    torch.save(cutoffs, os.path.join(args.output_dir, f'ultrafeedback_cutoffs_input_layer_{args.input_layer}_output_layer_{args.output_layer}_p_act_{p_act}{suffix}.pt'))
    torch.save(conditional_chosen_avg_acts, os.path.join(args.output_dir, f'ultrafeedback_conditional_chosen_avg_acts_input_layer_{args.input_layer}_output_layer_{args.output_layer}_p_act_{p_act}{suffix}.pt'))
    torch.save(conditional_rejected_avg_acts, os.path.join(args.output_dir, f'ultrafeedback_conditional_rejected_avg_acts_input_layer_{args.input_layer}_output_layer_{args.output_layer}_p_act_{p_act}{suffix}.pt'))


if __name__ == "__main__":
    main()
