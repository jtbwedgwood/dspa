"""
Finetune gemma-scope or llama-scope SAE.
"""

import argparse
import os
import torch

from datasets import load_dataset
from sae_lens import (
    SAE,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    JumpReLUTrainingSAEConfig,
    TopKTrainingSAEConfig,
    LoggingConfig
)


# config
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dataset_chunk_size = 512


def main():
    parser = argparse.ArgumentParser(
        description="Finetune gemma-scope or llama-scope SAE."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the pretokenized dataset directory."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the finetuned SAE model."
    )
    parser.add_argument(
        "--sae_model_path",
        type=str,
        required=True,
        help="Path to the pretrained SAE model."
    )
    parser.add_argument(
        "--layer",
        type=int,
        required=True,
        help="Layer number of the model to finetune SAE for."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--big_gemma",
        action='store_true',
        help="Whether to use gemma-2-9b instead of gemma-2-2b (gemma only)."
    )
    parser.add_argument(
        "--scope",
        type=str,
        choices=["gemma", "llama"],
        default="gemma",
        help="SAE scope to finetune."
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from."
    )
    parser.add_argument(
        "--use_wandb",
        action='store_true',
        help="Enable Weights & Biases logging."
    )
    args = parser.parse_args()

    # load pretrained SAE and save to disk
    if args.scope == "llama" and args.big_gemma:
        raise ValueError("--big_gemma is only valid with --scope gemma.")

    if args.scope == "gemma":
        gemma_size = "9b" if args.big_gemma else "2b"
        scope_settings = {
            "release": f"gemma-scope-{gemma_size}-pt-res-canonical",
            "sae_id": f"layer_{args.layer}/width_16k/canonical",
            "model_name": f"google/gemma-2-{gemma_size}",
            "wandb_project": f"gemma-scope-{gemma_size}-pt-res-hhrlhf-finetune",
            "batch_size": 512 if args.big_gemma else 4096,
            "n_batches_in_buffer": 2 if args.big_gemma else 16,
            "sae_training_type": "jumprelu",
        }
    else:
        scope_settings = {
            "release": "llama_scope_lxr_8x",
            "sae_id": f"l{args.layer}r_8x",
            "model_name": "meta-llama/Llama-3.1-8B",
            "wandb_project": "llama-scope-lxr-8x-finetune",
            "batch_size": 512,
            "n_batches_in_buffer": 2,
            "sae_training_type": "topk",
        }

    pretrained_sae = SAE.from_pretrained(
        release=scope_settings["release"],
        sae_id=scope_settings["sae_id"],
        device="cpu",
    )
    d_in = pretrained_sae.cfg.d_in
    d_sae = pretrained_sae.cfg.d_sae
    topk_k = None
    if scope_settings["sae_training_type"] == "topk":
        topk_k = getattr(pretrained_sae.cfg, "k", None)
        if topk_k is None:
            topk_k = getattr(pretrained_sae.cfg, "top_k", None)
        if topk_k is None:
            topk_k = getattr(pretrained_sae.cfg, "l0", None)
        if topk_k is None:
            topk_k = 50
    # Ensure tensors are contiguous before safetensors save.
    for _, param in pretrained_sae.named_parameters():
        if not param.is_contiguous():
            param.data = param.data.contiguous()
    for _, buf in pretrained_sae.named_buffers():
        if not buf.is_contiguous():
            buf.data = buf.data.contiguous()
    pretrained_sae.save_model(args.sae_model_path)

    # clean up SAE so it doesn't take up space
    del pretrained_sae
    import gc; gc.collect()
    torch.cuda.empty_cache()

    # ensure output_dir exists and has checkpoints subfolder
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(checkpoint_path, exist_ok=True)

    # load dataset to get numb  cer of tokens
    dataset = load_dataset(args.dataset_path, split='train')
    total_dataset_tokens = dataset_chunk_size * len(dataset)
    print("Total dataset tokens:", total_dataset_tokens)
    print('Dataset columns:', dataset.column_names)

    # define config
    training_tokens = 2 * total_dataset_tokens # 2 epochs
    batch_size = scope_settings["batch_size"]
    n_batches_in_buffer = scope_settings["n_batches_in_buffer"]
    total_training_steps = training_tokens // batch_size
    if scope_settings["sae_training_type"] == "jumprelu":
        sae_training_cfg = JumpReLUTrainingSAEConfig(
            d_in=d_in,
            d_sae=d_sae,
            apply_b_dec_to_input=True,
            normalize_activations="expected_average_only_in",
            l0_coefficient=1.0,
            l0_warm_up_steps=total_training_steps // 10,
            jumprelu_sparsity_loss_mode="step",
            jumprelu_bandwidth=0.1,
            jumprelu_init_threshold=0.01,
            pre_act_loss_coefficient=0.0,
        )
    else:
        sae_training_cfg = TopKTrainingSAEConfig(
            d_in=d_in,
            d_sae=d_sae,
            k=topk_k,
        )
    logger_cfg = None
    if args.use_wandb:
        logger_cfg = LoggingConfig(
            log_to_wandb=True,
            wandb_project=scope_settings["wandb_project"],
            wandb_log_frequency=30,
            eval_every_n_wandb_logs=20
        )
    cfg = LanguageModelSAERunnerConfig(
        sae=sae_training_cfg,
        model_name=scope_settings["model_name"],
        hook_name=f'blocks.{args.layer}.hook_resid_post',
        dataset_path=args.dataset_path,
        from_pretrained_path=args.sae_model_path,
        is_dataset_tokenized=True,
        streaming=False,
        lr=1e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        lr_scheduler_name='constant',
        lr_warm_up_steps=0,
        lr_decay_steps=total_training_steps // 5,
        train_batch_size_tokens=batch_size,
        context_size=dataset_chunk_size,
        n_batches_in_buffer=n_batches_in_buffer,
        training_tokens=training_tokens,
        store_batch_size_prompts=16,
        feature_sampling_window=1000,
        dead_feature_window=1000,
        dead_feature_threshold=1e-4,
        logger=logger_cfg,
        device=device,
        n_checkpoints=10,
        checkpoint_path=checkpoint_path,
        output_path=None,
        dtype="bfloat16",
        model_from_pretrained_kwargs={"dtype": "bfloat16"},
        seed=args.seed,
        eval_batch_size_prompts=4,
        n_eval_batches=4,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    # train SAE and save
    sae = LanguageModelSAETrainingRunner(
        cfg
    ).run()
    sae.save_inference_model(args.output_dir)


if __name__ == "__main__":
    main()
