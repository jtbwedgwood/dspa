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
