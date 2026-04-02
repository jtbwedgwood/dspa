"""
Train or finetune an SAE across Gemma, Llama, and Qwen workflows.

Default behavior preserves the existing "train from scratch" path. Additional
scopes reuse the same entrypoint for pretrained Gemma/Llama SAEs and the
Qwen3 dictionary-learning checkpoints used in the Qwen finetuning epic.
"""

import argparse
import gc
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from sae_lens import (
    SAE,
    BatchTopKTrainingSAEConfig,
    JumpReLUTrainingSAEConfig,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    TopKTrainingSAEConfig,
)
from sae_lens.training import activations_store as sae_activations_store


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_CHUNK_SIZE = 512
SOURCE_QWEN_REPO = "adamkarvonen/qwen3-8b-saes"
SOURCE_QWEN_PREFIX = "saes_Qwen_Qwen3-8B_batch_top_k"
DEFAULT_QWEN_HIGH_NORM_MULTIPLIER = 10.0


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def load_dataset_token_count(dataset_path: str) -> int:
    dataset = load_dataset(dataset_path, split="train")
    total_dataset_tokens = DATASET_CHUNK_SIZE * len(dataset)
    log(f"Total dataset tokens: {total_dataset_tokens}")
    log(f"Dataset columns: {dataset.column_names}")
    return total_dataset_tokens


def ensure_contiguous_sae(sae: SAE) -> None:
    for _, param in sae.named_parameters():
        if not param.is_contiguous():
            param.data = param.data.contiguous()
    for _, buf in sae.named_buffers():
        if not buf.is_contiguous():
            buf.data = buf.data.contiguous()


def install_qwen_high_norm_filter(multiplier: float) -> None:
    stats = {
        "calls": 0,
        "filtered_norm": 0,
        "filtered_special": 0,
        "kept": 0,
    }
    original_filter = sae_activations_store._filter_buffer_acts

    def _filter_buffer_acts_with_qwen_norm(
        buffer: tuple[torch.Tensor, torch.Tensor | None],
        exclude_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        activations, tokens = buffer
        mask = torch.zeros(
            activations.shape[0],
            dtype=torch.bool,
            device=activations.device,
        )

        if tokens is not None and exclude_tokens is not None:
            special_mask = torch.isin(tokens, exclude_tokens)
            mask |= special_mask
            stats["filtered_special"] += int(special_mask.sum().item())

        norms = activations.norm(dim=-1)
        median_norm = norms.median()
        norm_mask = norms > (median_norm * multiplier)
        mask |= norm_mask
        stats["filtered_norm"] += int(norm_mask.sum().item())

        kept = activations[~mask]
        if kept.numel() == 0:
            log(
                "Qwen high-norm filter would remove an entire activation batch; "
                "falling back to the unfiltered batch."
            )
            return original_filter(buffer, exclude_tokens)

        stats["calls"] += 1
        stats["kept"] += int((~mask).sum().item())
        if stats["calls"] <= 3 or stats["calls"] % 100 == 0:
            total_seen = stats["kept"] + stats["filtered_norm"] + stats["filtered_special"]
            filtered_ratio = (
                (stats["filtered_norm"] + stats["filtered_special"]) / total_seen
                if total_seen
                else 0.0
            )
            log(
                "Qwen high-norm filter stats: "
                f"calls={stats['calls']} "
                f"filtered_norm={stats['filtered_norm']} "
                f"filtered_special={stats['filtered_special']} "
                f"kept={stats['kept']} "
                f"filtered_ratio={filtered_ratio:.6f}"
            )
        return kept

    sae_activations_store._filter_buffer_acts = _filter_buffer_acts_with_qwen_norm
    log(f"Installed Qwen high-norm filter with multiplier={multiplier}")


def prepare_qwen_source_sae(
    *,
    layer: int,
    trainer: int,
    sae_model_path: Path,
) -> tuple[int, int, int]:
    remote_prefix = (
        f"{SOURCE_QWEN_PREFIX}/resid_post_layer_{layer}/trainer_{trainer}"
    )
    log(
        "Downloading Qwen source SAE "
        f"from {SOURCE_QWEN_REPO}:{remote_prefix}"
    )
    config_path = hf_hub_download(
        SOURCE_QWEN_REPO,
        f"{remote_prefix}/config.json",
        repo_type="model",
    )
    weights_path = hf_hub_download(
        SOURCE_QWEN_REPO,
        f"{remote_prefix}/ae.pt",
        repo_type="model",
    )

    with open(config_path, encoding="utf-8") as f:
        source_cfg = json.load(f)
    source_weights = torch.load(weights_path, map_location="cpu")

    trainer_cfg = source_cfg["trainer"]
    d_in = int(trainer_cfg["activation_dim"])
    d_sae = int(trainer_cfg["dict_size"])
    k = int(trainer_cfg["k"])

    sae_model_path.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "W_enc": source_weights["encoder.weight"].T.contiguous(),
            "b_enc": source_weights["encoder.bias"].contiguous(),
            "W_dec": source_weights["decoder.weight"].T.contiguous(),
            "b_dec": source_weights["b_dec"].contiguous(),
        },
        sae_model_path / "sae_weights.safetensors",
    )

    cfg = {
        "architecture": "topk",
        "d_in": d_in,
        "d_sae": d_sae,
        "k": k,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "use_sparse_activations": False,
        "aux_loss_coefficient": 1.0,
        "rescale_acts_by_decoder_norm": False,
        "metadata": {
            "model_name": "Qwen/Qwen3-8B",
            "hook_name": f"blocks.{layer}.hook_resid_post",
            "source_repo": SOURCE_QWEN_REPO,
            "source_layer": layer,
            "source_trainer": trainer,
            "source_threshold": float(source_weights["threshold"].item()),
            "model_from_pretrained_kwargs": {"dtype": "bfloat16"},
        },
    }
    with open(sae_model_path / "cfg.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    log(
        "Prepared Qwen source SAE "
        f"(layer={layer}, trainer={trainer}, d_in={d_in}, d_sae={d_sae}, k={k})"
    )
    return d_in, d_sae, k


def prepare_pretrained_sae(
    *,
    args: argparse.Namespace,
    sae_model_path: Path,
) -> dict[str, Any]:
    if args.scope == "gemma":
        gemma_size = "9b" if args.big_gemma else "2b"
        scope_settings = {
            "release": f"gemma-scope-{gemma_size}-pt-res-canonical",
            "sae_id": f"layer_{args.layer}/width_16k/canonical",
            "model_name": f"google/gemma-2-{gemma_size}",
            "wandb_project": f"gemma-scope-{gemma_size}-pt-res-hhrlhf-finetune",
            "batch_size": 512 if args.big_gemma else 4096,
            "n_batches_in_buffer": 2 if args.big_gemma else 16,
            "training_kind": "jumprelu",
            "dtype": "bfloat16",
        }
        pretrained_sae = SAE.from_pretrained(
            release=scope_settings["release"],
            sae_id=scope_settings["sae_id"],
            device="cpu",
        )
        ensure_contiguous_sae(pretrained_sae)
        sae_model_path.mkdir(parents=True, exist_ok=True)
        pretrained_sae.save_model(sae_model_path)
        d_in = pretrained_sae.cfg.d_in
        d_sae = pretrained_sae.cfg.d_sae
        log(
            "Saved Gemma source SAE "
            f"(layer={args.layer}, d_in={d_in}, d_sae={d_sae})"
        )
        del pretrained_sae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            **scope_settings,
            "d_in": d_in,
            "d_sae": d_sae,
            "topk_k": None,
        }

    if args.scope == "llama":
        scope_settings = {
            "release": "llama_scope_lxr_8x",
            "sae_id": f"l{args.layer}r_8x",
            "model_name": "meta-llama/Llama-3.1-8B",
            "wandb_project": "llama-scope-lxr-8x-finetune",
            "batch_size": 512,
            "n_batches_in_buffer": 2,
            "training_kind": "topk",
            "dtype": "bfloat16",
        }
        pretrained_sae = SAE.from_pretrained(
            release=scope_settings["release"],
            sae_id=scope_settings["sae_id"],
            device="cpu",
        )
        topk_k = getattr(pretrained_sae.cfg, "k", None)
        if topk_k is None:
            topk_k = getattr(pretrained_sae.cfg, "top_k", None)
        if topk_k is None:
            topk_k = getattr(pretrained_sae.cfg, "l0", None)
        if topk_k is None:
            topk_k = 50
        ensure_contiguous_sae(pretrained_sae)
        sae_model_path.mkdir(parents=True, exist_ok=True)
        pretrained_sae.save_model(sae_model_path)
        d_in = pretrained_sae.cfg.d_in
        d_sae = pretrained_sae.cfg.d_sae
        log(
            "Saved Llama source SAE "
            f"(layer={args.layer}, d_in={d_in}, d_sae={d_sae}, k={topk_k})"
        )
        del pretrained_sae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            **scope_settings,
            "d_in": d_in,
            "d_sae": d_sae,
            "topk_k": int(topk_k),
        }

    if args.scope == "qwen":
        d_in, d_sae, topk_k = prepare_qwen_source_sae(
            layer=args.layer,
            trainer=args.qwen_trainer,
            sae_model_path=sae_model_path,
        )
        return {
            "model_name": "Qwen/Qwen3-8B",
            "wandb_project": "qwen3-8b-saes-hhrlhf-finetune",
            "batch_size": 512,
            "n_batches_in_buffer": 2,
            "training_kind": "topk",
            "dtype": "bfloat16",
            "d_in": d_in,
            "d_sae": d_sae,
            "topk_k": topk_k,
        }

    raise ValueError(f"Unsupported pretrained scope: {args.scope}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or finetune an SAE.")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the pretokenized dataset directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the trained or finetuned SAE model.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        required=True,
        help="Layer of the language model to attach the SAE.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--scope",
        type=str,
        choices=["scratch", "gemma", "llama", "qwen"],
        default="scratch",
        help="Which SAE workflow to run.",
    )
    parser.add_argument(
        "--big_gemma",
        action="store_true",
        help="Use gemma-2-9b instead of gemma-2-2b in gemma scope.",
    )
    parser.add_argument(
        "--sae_model_path",
        type=str,
        default=None,
        help="Where to stage the source SAE checkpoint for finetuning.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--qwen_trainer",
        type=int,
        default=0,
        help="Trainer index to load for Qwen scope.",
    )
    parser.add_argument(
        "--training_tokens",
        type=int,
        default=None,
        help="Override the number of training tokens.",
    )
    parser.add_argument(
        "--n_checkpoints",
        type=int,
        default=None,
        help="Override the number of checkpoints to save during training.",
    )
    parser.add_argument(
        "--qwen_high_norm_multiplier",
        type=float,
        default=DEFAULT_QWEN_HIGH_NORM_MULTIPLIER,
        help=(
            "For Qwen scope, drop activations with norm above this multiple of the "
            "batch median before SAE updates. Set to 0 to disable."
        ),
    )
    args = parser.parse_args()

    if args.scope != "gemma" and args.big_gemma:
        raise ValueError("--big_gemma is only valid with --scope gemma.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoints"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    total_dataset_tokens = load_dataset_token_count(args.dataset_path)
    training_tokens = args.training_tokens or (2 * total_dataset_tokens)

    logger_cfg = LoggingConfig(log_to_wandb=False)

    if args.scope == "scratch":
        batch_size = 4096
        total_training_steps = max(1, training_tokens // batch_size)
        if args.use_wandb:
            logger_cfg = LoggingConfig(
                log_to_wandb=True,
                wandb_project="sae-from-scratch-hhrlhf",
                wandb_log_frequency=30,
                eval_every_n_wandb_logs=20,
            )
        cfg = LanguageModelSAERunnerConfig(
            sae=BatchTopKTrainingSAEConfig(
                d_in=2304,
                d_sae=1024,
                k=32,
            ),
            model_name="google/gemma-2-2b",
            hook_name=f"blocks.{args.layer}.hook_resid_post",
            dataset_path=args.dataset_path,
            dataset_trust_remote_code=False,
            is_dataset_tokenized=True,
            streaming=False,
            lr=5e-5,
            adam_beta1=0.9,
            adam_beta2=0.999,
            lr_scheduler_name="constant",
            lr_warm_up_steps=0,
            lr_decay_steps=max(1, total_training_steps // 5),
            train_batch_size_tokens=batch_size,
            context_size=DATASET_CHUNK_SIZE,
            n_batches_in_buffer=16,
            training_tokens=training_tokens,
            store_batch_size_prompts=16,
            feature_sampling_window=1000,
            dead_feature_window=1000,
            dead_feature_threshold=1e-4,
            logger=logger_cfg,
            device=DEVICE,
            n_checkpoints=0 if args.n_checkpoints is None else args.n_checkpoints,
            checkpoint_path=str(checkpoint_path),
            output_path=None,
            dtype="float32",
            seed=args.seed,
            eval_batch_size_prompts=4,
            n_eval_batches=4,
            resume_from_checkpoint=args.resume_from_checkpoint,
        )
        log("Launching scratch SAE training")
        sae = LanguageModelSAETrainingRunner(cfg).run()
        sae.save_inference_model(output_dir)
        log("Saved trained SAE")
        return

    sae_model_path = (
        Path(args.sae_model_path)
        if args.sae_model_path is not None
        else output_dir / "source_sae"
    )
    if args.scope == "qwen" and args.qwen_high_norm_multiplier > 0:
        install_qwen_high_norm_filter(args.qwen_high_norm_multiplier)
    scope_settings = prepare_pretrained_sae(
        args=args,
        sae_model_path=sae_model_path,
    )
    batch_size = int(scope_settings["batch_size"])
    total_training_steps = max(1, training_tokens // batch_size)

    if scope_settings["training_kind"] == "jumprelu":
        sae_training_cfg = JumpReLUTrainingSAEConfig(
            d_in=int(scope_settings["d_in"]),
            d_sae=int(scope_settings["d_sae"]),
            apply_b_dec_to_input=True,
            normalize_activations="expected_average_only_in",
            l0_coefficient=1.0,
            l0_warm_up_steps=max(1, total_training_steps // 10),
            jumprelu_sparsity_loss_mode="step",
            jumprelu_bandwidth=0.1,
            jumprelu_init_threshold=0.01,
            pre_act_loss_coefficient=0.0,
        )
    else:
        sae_training_cfg = TopKTrainingSAEConfig(
            d_in=int(scope_settings["d_in"]),
            d_sae=int(scope_settings["d_sae"]),
            k=int(scope_settings["topk_k"]),
            rescale_acts_by_decoder_norm=(args.scope == "llama"),
        )

    if args.use_wandb:
        logger_cfg = LoggingConfig(
            log_to_wandb=True,
            wandb_project=str(scope_settings["wandb_project"]),
            wandb_log_frequency=30,
            eval_every_n_wandb_logs=20,
        )

    cfg = LanguageModelSAERunnerConfig(
        sae=sae_training_cfg,
        model_name=str(scope_settings["model_name"]),
        hook_name=f"blocks.{args.layer}.hook_resid_post",
        dataset_path=args.dataset_path,
        dataset_trust_remote_code=False,
        from_pretrained_path=str(sae_model_path),
        is_dataset_tokenized=True,
        streaming=False,
        lr=1e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        lr_scheduler_name="constant",
        lr_warm_up_steps=0,
        lr_decay_steps=max(1, total_training_steps // 5),
        train_batch_size_tokens=batch_size,
        context_size=DATASET_CHUNK_SIZE,
        n_batches_in_buffer=int(scope_settings["n_batches_in_buffer"]),
        training_tokens=training_tokens,
        store_batch_size_prompts=16,
        feature_sampling_window=1000,
        dead_feature_window=1000,
        dead_feature_threshold=1e-4,
        logger=logger_cfg,
        device=DEVICE,
        n_checkpoints=10 if args.n_checkpoints is None else args.n_checkpoints,
        checkpoint_path=str(checkpoint_path),
        output_path=None,
        dtype=str(scope_settings["dtype"]),
        model_from_pretrained_kwargs={"dtype": str(scope_settings["dtype"])},
        seed=args.seed,
        eval_batch_size_prompts=4,
        n_eval_batches=4,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    log(
        "Launching finetune run "
        f"(scope={args.scope}, layer={args.layer}, training_tokens={training_tokens})"
    )
    sae = LanguageModelSAETrainingRunner(cfg).run()
    sae.save_inference_model(output_dir)
    log("Saved finetuned SAE")


if __name__ == "__main__":
    main()
