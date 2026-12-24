# Changelog

## 0.4.5 - 2026-12-23
Security, training correctness, privacy hygiene, and CI hardening release:

- **Safe Checkpoints & Atomic Saves (`sarych/checkpoint.py`, `scripts/generate_*.py`, `scripts/diagnose_sft_v0_4.py`, `scripts/eval_sarych.py`):**
  - Switched checkpoint loading to `torch.load(..., weights_only=True)` by default across `load_checkpoint_file`, `load_checkpoint`, `load_model_from_checkpoint`, and all CLI scripts (explicit opt-in `--allow-unsafe-checkpoint` / `allow_unsafe_legacy=True` for trusted legacy checkpoints).
  - Serialized NumPy and Python RNG states as pure-Python primitives in `save_checkpoint` so deterministic resume works cleanly under `weights_only=True`.
  - Made step, `checkpoint_latest.pt`, and `checkpoint_best.pt` writes atomic via temp files + `os.replace()`.
  - Eliminated duplicate double-`torch.load` calls in generation/diagnostic scripts and single-loaded checkpoints across all prompts in `scripts/eval_sarych.py`.
- **Training, Inference & Data Pipeline Bugfixes (`sarych/train.py`, `scripts/train_sft_v0_4.py`, `sarych/model.py`, `sarych/sampling.py`, `sarych/sft.py`, `sarych/instruction_lite_factory/`):**
  - Fixed `grad_accumulation_steps` train-loss logging inflation (`loss_accum` was previously multiplied by `grad_accumulation_steps`, inflating logged loss by 4x on v0.3 runs and 2x on v0.4 runs).
  - Fixed `checkpoint_best.pt` saving when `eval_every` and `checkpoint_every` are not aligned, initialized `ThroughputMeter` from resumed token counts, and returned actual `completed_step` on `KeyboardInterrupt`.
  - Added missing `model.eval()` call in `scripts/generate_instruct_v0_4.py`, upcast `RMSNorm` variance to FP32 for BF16/FP16 numerical stability, and tightened geometry/input validation across `SarychConfig`, `SarychLM`, `generate_tokens`, datasets, and `uint16` tokenizer vocab checks.
  - Fixed `validate_scored_sft_row` accepting booleans/NaN/Inf, prevented score-rejected replay rows from poisoning `seen_replay_output_hashes`, replaced O(N^2) instruction dedup scan with O(1) frozenset lookup, and fixed `validate_shards` / `validate_repairs` crashing on malformed JSONL lines.
  - Hardened `scripts/download_tinystories.py` (HTTPS validation, HTTP 416 recovery, non-empty payload check) and eliminated shell quoting risks in `scripts/sync_to_wsl.ps1`.
- **Privacy, Packaging & GitHub Standards (`.github/`, `LICENSE`, `pyproject.toml`, `README.md`, `docs/`):**
  - Removed all machine-specific local paths from scripts and documentation and standardized external dataset defaults to portable `../sft-examples` (with `SARYCH_SFT_DIR` override).
  - Added SHA-pinned GitHub Actions CI (`3.11` & `3.12`), CodeQL SAST, OpenSSF Scorecard, Dependabot (`pip` + `github-actions`), `.github/SECURITY.md`, MIT `LICENSE`, and pure-Python + PyTorch hardening test suites.

## 0.4.4 - 2026-05-31
- Added strict behavioral evaluator (`scripts/eval_instruction_lite_v0_4.py --strict-behavioral`, `scripts/compare_instruction_lite_evals.py`), expected-behavior rubric (`evals/v0_4_instruction_lite_expected.json`), and build filter audit + trusted source policy (`scripts/audit_sft_build_filter.py`).
- Added shard-based instruction-lite data factory (`sarych/instruction_lite_factory/`, `scripts/run_instruction_lite_factory.py`) with prompt generation, validation strictness tiers, repair packs, merge, and audit sampling.
- Added fixed 40-prompt instruction-lite eval suite (`evals/v0_4_instruction_lite_prompts.jsonl`), deterministic 1500-seed generator, validator, mix builder, and conservative LR configs (`1e-5`, `5e-6`, `3e-6`).

## 0.4.3 - 2026-05-31
- Added source-aware TinyStories replay filtering (`--replay-source-prefix`, `--keep-replay-duplicates`, `--replay-dedup-mode`, `--disable-replay-low-diversity-filter`) and per-source manifest accounting.
- Added Dolly-lite filtering (`scripts/convert_dolly_lite_to_sft.py`), TinyStories replay generator (`scripts/make_tinystories_replay_sft.py`), source mixer (`scripts/mix_sft_sources.py`), and SFT experiment grid runner (`scripts/run_sft_experiment_grid.py`).

## 0.4.0 - 2026-05-30
- Added v0.4 SFT infrastructure (`sarych/sft.py`, `scripts/build_sft_dataset.py`, `scripts/train_sft_v0_4.py`, `scripts/generate_instruct_v0_4.py`, `scripts/eval_sarych.py`, `scripts/diagnose_sft_v0_4.py`) with output-only loss masking over literal `<|user|>`, `<|assistant|>`, and `<|endoftext|>` markers.
- Added deterministic SFT seed generator, shard merger, and JSONL analyzer (`scripts/make_sft_seed_prompts.py`, `scripts/merge_sft_shards.py`, `scripts/analyze_sft_jsonl.py`).

## 0.3.0 - 2026-05-30
- Completed `sarych-30m-tinystories-base`: 29,770,944-parameter decoder-only model trained for 10,000 steps (327,680,000 tokens) on TinyStories with best validation loss `1.493` and `3.53 GB` peak CUDA memory (BF16).
- Added streaming uint16 dataset preparation with separate validation files (`--val-input`) and v0.3 training/generation scripts.

## 0.2.0 - 2026-05-30
- Implemented byte-level BPE tokenizer wrapper (`sarych/tokenizer_bpe.py`), `uint16` NumPy memmap dataset (`sarych/data_text.py`), optional resumable TinyStories downloader (`scripts/download_tinystories.py`), and `sarych-5m-tinystories-smoke` pipeline.
- Included `v0.1` synthetic sanity pipeline (`sarych/model.py`, `sarych/train.py`, `sarych/checkpoint.py`, `sarych/sampling.py`, `sarych/reporting.py`, `sarych/env_report.py`).
