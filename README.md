# SARYCH-LM

[![CI](https://github.com/Apartman36/sarych-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/Apartman36/sarych-lm/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Apartman36/sarych-lm/actions/workflows/codeql.yml/badge.svg)](https://github.com/Apartman36/sarych-lm/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Apartman36/sarych-lm/badge)](https://scorecard.dev/viewer/?uri=github.com/Apartman36/sarych-lm)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

From-scratch 30M-parameter PyTorch decoder-only small language model stack built stage by stage: Transformer architecture (RMSNorm, RoPE, SwiGLU, tied embeddings), byte-level BPE tokenizer, `uint16` memmap data pipeline, atomic `weights_only=True` checkpointing with deterministic RNG resume, output-only SFT, and strict behavioral evaluation.

> Note: SARYCH-LM is an open engineering and systems research project, not a production or factual general assistant.

## v0.3 Base Model Metrics (`sarych-30m-tinystories-base`)

| Metric | Value |
| :--- | :--- |
| Trainable parameters | 29,770,944 (~30M) |
| Training steps | 10,000 |
| Tokens processed | 327,680,000 (327.7M) |
| Best validation loss | 1.493 |
| Final train loss | 1.481 per micro-batch* |
| Peak CUDA VRAM | 3.53 GB (BF16 autocast, RTX 5060 Ti 16GB) |
| Corpus | `TinyStories-train.txt` / `TinyStories-valid.txt` |

*\*Historically logged as 5.924 before fixing a 4x gradient-accumulation loss-logging bug in v0.4.5.*

![SARYCH-LM training progression and milestone metrics](docs/assets/chart-progression.png)

## Architecture

- **Core:** Decoder-only Transformer (`sarych/model.py`) with pre-norm FP32-variance RMSNorm, RoPE on Q/K, SwiGLU MLP, Flash/SDPA causal self-attention, and tied input/output embeddings
- **v0.3 30M dimensions:** 10 layers, 8 attention heads, `n_embd=448`, `d_ff=1344`, `block_size=512`, `vocab_size=8192`, `bias=False`, `dropout=0.0`
- **Tokenizer:** Byte-level BPE via `tokenizers` (`sarych/tokenizer_bpe.py`), special tokens `<|endoftext|>` and `<|pad|>`
- **Checkpointing:** Atomic temp-file writes with `torch.load(..., weights_only=True)` by default and pure-Python serialized RNG states (`sarych/checkpoint.py`)
- **v0.4 SFT:** Output-only cross-entropy loss masking (`IGNORE_INDEX = -100`) on literal `<|user|>` / `<|assistant|>` / `<|endoftext|>` chat markers without expanding vocabulary

## Milestones

- **v0.1 (`sarych-5m-sanity`):** Synthetic-token sanity pipeline for model, AdamW, warmup+cosine schedule, checkpoint/resume, JSONL logging, and environment reporting
- **v0.2 (`sarych-5m-tinystories-smoke`):** Byte-level BPE tokenizer, `uint16` memmap datasets, smoke training, and text generation
- **v0.3 (`sarych-30m-tinystories-base`):** 29.8M-parameter TinyStories base model trained for 327.7M tokens
- **v0.4 / v0.4.5 (`sarych-30m-instruct`):** Offline SFT data filtering, replay mixing, shard-based instruction-lite factory, strict 40-prompt behavioral evaluator, and security/CI hardening

## Quickstart

### 1. Install and run tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

### 2. Run a tiny CPU smoke pipeline (offline, uses committed sample)

```bash
python scripts/train_tokenizer_v0_2.py \
  --input data/samples/tiny_stories_sample.txt \
  --output data/tokenizers/sarych_bpe_4096_sample.json \
  --vocab-size 4096

python scripts/prepare_text_dataset_v0_2.py \
  --input data/samples/tiny_stories_sample.txt \
  --tokenizer data/tokenizers/sarych_bpe_4096_sample.json \
  --output-dir data/processed/v0_2_sample \
  --block-size 256

python scripts/train_v0_2.py \
  --config configs/v0_2_tinystories_smoke.yaml \
  --max-steps 20 \
  --device cpu \
  --no-resume

python scripts/generate_v0_2.py \
  --checkpoint runs/v0_2_tinystories_smoke/checkpoints/checkpoint_latest.pt \
  --tokenizer data/tokenizers/sarych_bpe_4096_sample.json \
  --prompt "Once upon a time" \
  --max-new-tokens 60 \
  --device cpu
```

### 3. Train 30M TinyStories base (single CUDA GPU)

```bash
python scripts/download_tinystories.py --all
python scripts/train_tokenizer_v0_2.py \
  --input data/raw/TinyStories-train.txt \
  --output data/tokenizers/sarych_bpe_8192_tinystories.json \
  --vocab-size 8192
python scripts/prepare_text_dataset_v0_2.py \
  --input data/raw/TinyStories-train.txt \
  --val-input data/raw/TinyStories-valid.txt \
  --tokenizer data/tokenizers/sarych_bpe_8192_tinystories.json \
  --output-dir data/processed/v0_3_tinystories_8192 \
  --block-size 512
python scripts/train_v0_3.py --config configs/v0_3_30m_tinystories_base.yaml
```

## Documentation

- [Engineering setup and commands](docs/dev_guide.md)
- [v0.3 model card](docs/model_card_v0_3.md) and [v0.4 model card](docs/model_card_v0_4.md)
- [v0.4 SFT experimentation](docs/sft_experimentation_v0_4.md) and [Xiaomi SFT data guide](docs/xiaomi_sft_data.md)
- [Instruction-lite v0.4](docs/instruction_lite_v0_4.md), [shard factory](docs/instruction_lite_factory_v0_4.md), and [evaluation guide](docs/eval_v0_4.md)
- [Earlier design notes (v0.1)](docs/v0_1_design.md) and [(v0.2)](docs/v0_2_design.md)
- [Changelog](CHANGELOG.md) and [Security Policy](.github/SECURITY.md)

## Repository Hygiene

Datasets, memmaps (`*.bin`), generated tokenizers, checkpoints (`*.pt`), training runs, logs, and caches are excluded via `.gitignore`. SARYCH-LM never calls external model APIs during dataset building, training, evaluation, or tests.

## License

[MIT](LICENSE)
