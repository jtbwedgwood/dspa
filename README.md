# DSPA: Dynamic SAE Steering for Data-Efficient Preference Alignment

Code for the paper "DSPA: Dynamic SAE Steering for Data-Efficient Preference Alignment".

Paper: https://arxiv.org/abs/2603.21461

DSPA is an inference-time preference alignment method that makes sparse autoencoder steering prompt-conditional. Instead of updating base-model weights, DSPA builds a sparse conditional-difference map from preference triples, then steers decoding by modifying only output SAE latents that are active for the current token.

## Layout

- `scripts/dspa.py`: core DSPA decoding logic
- `scripts/export_dspa_inputs.py`: builds the conditional-difference inputs from preference data
- `scripts/mt_bench_dspa.py`: MT-Bench generation with DSPA
- `scripts/alpacaeval_dspa.py`: AlpacaEval generation with DSPA
- `scripts/train_sae.py` and `scripts/finetune_sae.py`: SAE training utilities
- `scripts/train_sft.py`: consolidated Gemma-2/Qwen3 SFT reproduction entrypoint
- `scripts/baselines/`: baseline training and evaluation scripts

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

- MT-Bench scripts expect an explicit path to `question.jsonl` and write FastChat-compatible answer files.
- AlpacaEval scripts fetch the public evaluation set via `datasets`.
- Models, datasets, SAE checkpoints, and outputs must be passed explicitly as command-line arguments in this release.

## Reproducing SFT models

The paper's Gemma-2 and Qwen3 SFT procedures are consolidated in
`scripts/train_sft.py`. Run `python -m scripts.train_sft --help` for all
overrides. The named profiles preserve the recovered training defaults; use a
distributed launcher for the 9B profile, whose recovered defaults select the
included ZeRO-3 configuration. A different DeepSpeed file can be supplied with
`--deepspeed-config`.

Gemma and Qwen use their public pretokenized datasets through the same codepath:
`james-wedgwood/hhrlhf-gemma-tokenized` and
`james-wedgwood/hhrlhf-qwen3-8b-tokenized`. Pass
`--rebuild-tokenized-data` to recreate either dataset from public HH-RLHF with
the appropriate tokenizer formatting and the shared response shuffle,
concatenation, and 512-token chunking steps.

The surviving historical trainer states indicate that the original Gemma SFT
runs saw one chosen conversation per training example, while these packed
datasets include both chosen and rejected conversations. The symmetric public
path above is therefore the clearest released recipe, but it may not reproduce
the historical Gemma optimizer trajectory exactly.
