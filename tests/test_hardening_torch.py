from __future__ import annotations

import json
import random
import warnings
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from sarych.checkpoint import (
    load_checkpoint,
    load_checkpoint_file,
    load_model_from_checkpoint,
    save_checkpoint,
)
from sarych.config import load_yaml_config
from sarych.model import RMSNorm, SarychConfig, SarychLM
from sarych.sampling import generate_tokens
from sarych.sft import build_sft_splits
from sarych.tokenizer_bpe import train_byte_bpe_tokenizer
from sarych.train import train_from_config


class _UntrustedPicklePayload:
    def __init__(self, marker: str = "legacy") -> None:
        self.marker = marker


def test_sarych_config_rejects_invalid_hyperparameters() -> None:
    for kwargs in (
        {"vocab_size": 0},
        {"block_size": 0},
        {"n_layer": 0},
        {"n_head": 0},
        {"n_embd": 0},
        {"d_ff": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"n_embd": 18, "n_head": 4},
        {"n_embd": 12, "n_head": 4},
        {"norm": "layernorm"},
        {"activation": "gelu"},
        {"position_encoding": "alibi"},
    ):
        with pytest.raises(ValueError):
            SarychConfig(**kwargs)


def test_model_forward_validation_and_rmsnorm_stability() -> None:
    cfg = SarychConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16, d_ff=32)
    model = SarychLM(cfg)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 0), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 9), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros((4,), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 4), dtype=torch.long), torch.zeros((1, 3), dtype=torch.long))

    norm = RMSNorm(16).to(dtype=torch.bfloat16)
    x_bf16 = torch.randn(2, 4, 16, dtype=torch.bfloat16) * 1e3
    out = norm(x_bf16)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_checkpoint_weights_only_default_atomic_and_rng_determinism(tmp_path: Path) -> None:
    cfg = SarychConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16, d_ff=32)
    model = SarychLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 32, (2, 8))
    _, loss = model(x, x)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    random.seed(77)
    np.random.seed(77)
    torch.manual_seed(77)

    ckpt_path = save_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizer=optimizer,
        scheduler_state={"last_lr": 1e-3, "last_step": 1},
        step=1,
        best_val_loss=2.0,
        config={"model": vars(cfg)},
        parameter_count=model.count_parameters(),
        is_best=True,
    )

    assert not list(tmp_path.glob("*.tmp"))
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = torch.rand(4)

    # Scramble RNG states then restore via default weights_only=True
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    loaded_model, meta = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    assert meta["step"] == 1
    assert torch.equal(loaded_model.transformer["wte"].weight, model.transformer["wte"].weight)

    load_checkpoint(ckpt_path, model=model, optimizer=optimizer, map_location="cpu")
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert torch.equal(torch.rand(4), expected_torch)


def test_checkpoint_fails_closed_on_untrusted_pickle_without_opt_in(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy_pickle.pt"
    torch.save({"legacy_obj": _UntrustedPicklePayload("ok")}, legacy_path)

    with pytest.raises(RuntimeError, match="weights_only=True"):
        load_checkpoint_file(legacy_path, map_location="cpu")

    with pytest.raises(ValueError, match="allow_unsafe_legacy=True"):
        load_checkpoint_file(legacy_path, map_location="cpu", weights_only=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        payload = load_checkpoint_file(legacy_path, map_location="cpu", allow_unsafe_legacy=True)
    assert payload["legacy_obj"].marker == "ok"
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_train_grad_accumulation_logs_true_mean_loss_and_saves_unaligned_best(tmp_path: Path) -> None:
    cfg = deepcopy(load_yaml_config("configs/v0_1_synthetic_sanity.yaml"))
    cfg["seed"] = 42
    cfg["model"].update(
        {
            "vocab_size": 32,
            "block_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "d_ff": 32,
        }
    )
    cfg["synthetic_data"].update(
        {
            "train_tokens": 256,
            "val_tokens": 128,
            "vocab_size": 32,
            "block_size": 8,
        }
    )
    run_dir = tmp_path / "accum_run"
    cfg["paths"] = {
        "run_dir": str(run_dir),
        "checkpoint_dir": str(run_dir / "checkpoints"),
        "log_path": str(run_dir / "train_log.jsonl"),
        "env_report_path": str(run_dir / "env_report.txt"),
        "sample_dir": str(run_dir / "samples"),
    }
    cfg["train"].update(
        {
            "device": "cpu",
            "dtype": "fp32",
            "max_steps": 2,
            "micro_batch_size": 2,
            "grad_accumulation_steps": 4,
            "eval_batch_size": 2,
            "eval_iters": 1,
            "log_every": 1,
            "eval_every": 1,
            "sample_every": 10,
            "checkpoint_every": 5,
            "save_best": True,
            "resume": False,
        }
    )

    result = train_from_config(cfg)
    assert result["final_step"] == 2
    assert (run_dir / "checkpoints" / "checkpoint_best.pt").exists()
    assert not (run_dir / "checkpoints" / "checkpoint_step_0000001.pt").exists()

    log_rows = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    # Random init CE loss over vocab=32 is ~ln(32) = 3.47; old 4x bug logged ~13.9
    assert log_rows[0]["train_loss"] < 6.0


def test_generate_tokens_validation_and_eval_mode_restore(tmp_path: Path) -> None:
    from scripts.generate_instruct_v0_4 import generate_instruct_from_model

    cfg = SarychConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16, d_ff=32, dropout=0.2)
    model = SarychLM(cfg)
    model.train()
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    out = generate_tokens(model, ids, max_new_tokens=2, temperature=0.0)
    assert out.shape == (1, 5)
    assert model.training is True

    for kwargs in (
        {"max_new_tokens": -1},
        {"max_new_tokens": 1, "temperature": -0.5},
        {"max_new_tokens": 1, "top_k": -1},
        {"max_new_tokens": 1, "vocab_size_limit": 0},
    ):
        with pytest.raises(ValueError):
            generate_tokens(model, ids, **kwargs)
    with pytest.raises(ValueError):
        generate_tokens(model, torch.zeros((1, 0), dtype=torch.long), max_new_tokens=1)

    corpus = tmp_path / "c.txt"
    corpus.write_text("<|user|>\nHi\n\n<|assistant|>\nHello there.<|endoftext|>\n", encoding="utf-8")
    tok = train_byte_bpe_tokenizer(input_paths=[corpus], output_path=tmp_path / "tok.json", vocab_size=300)
    model_tok = SarychLM(SarychConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=16, d_ff=32, dropout=0.2))
    model_tok.train()
    text = generate_instruct_from_model(
        model=model_tok,
        tokenizer=tok,
        device=torch.device("cpu"),
        instruction="Hi",
        max_new_tokens=2,
        temperature=0.0,
    )
    assert isinstance(text, str)
    assert model_tok.training is False


def test_replay_score_rejection_does_not_poison_output_dedup(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text(
        "<|user|>\nWrite a short simple story.\n\n<|assistant|>\n"
        "A kind little fox found a small red kite near the garden gate and asked Owl for help fixing the string.<|endoftext|>\n",
        encoding="utf-8",
    )
    tok_path = tmp_path / "tok.json"
    train_byte_bpe_tokenizer(input_paths=[corpus], output_path=tok_path, vocab_size=384)

    shared_output = (
        "A kind little fox found a small red kite beside the sunny garden gate. "
        "He asked Owl for help, fixed the tangled string, and watched the kite fly happily."
    )
    rows = [
        {
            "id": "replay_bad_score",
            "source": "tinystories_replay",
            "task_type": "story_writing",
            "instruction": "Write a short simple story.",
            "input": "",
            "output": shared_output,
            "language": "en",
            "metadata": {},
        },
        {
            "id": "replay_good_score",
            "source": "tinystories_replay",
            "task_type": "story_writing",
            "instruction": "Write a short simple story.",
            "input": "",
            "output": shared_output,
            "language": "en",
            "metadata": {},
        },
    ]
    scores = [
        {"id": "s1", "example_id": "replay_bad_score", "scores": {"safety": 2, "coherence": 5}, "judge": {"model": "t"}},
        {"id": "s2", "example_id": "replay_good_score", "scores": {"safety": 5, "coherence": 5}, "judge": {"model": "t"}},
    ]
    raw_path = tmp_path / "raw.jsonl"
    scored_path = tmp_path / "scored.jsonl"
    raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    scored_path.write_text("\n".join(json.dumps(s) for s in scores) + "\n", encoding="utf-8")

    manifest = build_sft_splits(
        raw_path=raw_path,
        scored_path=scored_path,
        tokenizer_path=tok_path,
        train_path=tmp_path / "train.jsonl",
        val_path=tmp_path / "val.jsonl",
        rejected_dir=tmp_path / "rejected",
        val_ratio=0.0,
        seed=1,
        max_seq_len=256,
        replay_source_prefix="tinystories_replay",
        keep_replay_duplicates=True,
        replay_dedup_mode="output_hash",
    )
    assert manifest["accepted_rows"] == 1
    assert manifest["rejected_counts"]["filtered"] == 1
    assert manifest["rejected_counts"]["duplicates"] == 0
