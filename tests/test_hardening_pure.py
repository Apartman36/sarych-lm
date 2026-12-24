from __future__ import annotations

import ast
import io
import json
import os
import py_compile
import re
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import yaml

from sarych.config import apply_cli_overrides, load_yaml_config
from sarych.env_report import collect_env_report
from sarych.instruction_lite_factory.audit import audit_sample
from sarych.instruction_lite_factory.repairs import make_repair_pack, validate_repairs
from sarych.instruction_lite_factory.shards import prepare_shards
from sarych.instruction_lite_factory.validation import validate_shards
from sarych.reporting import ThroughputMeter
from sarych.sft import (
    _is_near_duplicate_instruction,
    _passes_content_filters,
    _passes_score_filter,
    _split_stratified,
    format_instruct_prompt,
    format_sft_text,
    validate_raw_sft_row,
    validate_scored_sft_row,
)
from scripts.compare_instruction_lite_evals import compare_eval_dirs
from scripts.convert_dolly_lite_to_sft import _external_default
from scripts.download_tinystories import _download
from scripts.eval_instruction_lite_v0_4 import strict_score_output

ROOT = Path(__file__).resolve().parents[1]


class TestRepositoryIntegrityAndHygiene(unittest.TestCase):
    def test_all_python_files_compile_and_parse(self) -> None:
        py_files = sorted(
            path
            for folder in ("sarych", "scripts", "tests")
            for path in (ROOT / folder).rglob("*.py")
        )
        self.assertGreater(len(py_files), 20)
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, path in enumerate(py_files):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                cfile = Path(tmpdir) / f"mod_{idx}.pyc"
                py_compile.compile(str(path), cfile=str(cfile), doraise=True)

    def test_no_personal_paths_or_stray_cyrillic_in_repo(self) -> None:
        forbidden_tokens = (
            "hustle" + "PC",
            "Pycharm" + "Projects",
            "/home/" + "anton",
        )
        cyrillic = re.compile(r"[\u0400-\u04FF]")
        checked_roots = ("sarych", "scripts", "docs", "configs", "prompts", ".github")
        files = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "pyproject.toml"]
        for folder in checked_roots:
            folder_path = ROOT / folder
            if folder_path.exists():
                files.extend(
                    p
                    for p in folder_path.rglob("*")
                    if p.is_file()
                    and "__pycache__" not in p.parts
                    and p.suffix.lower() not in {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico"}
                )
        for path in files:
            text = path.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, text, f"Found forbidden path token in {path}")
            self.assertIsNone(cyrillic.search(text), f"Found unexpected Cyrillic text in {path}")

    def test_no_unsafe_torch_load_or_yaml_load_outside_checkpoint_opt_in(self) -> None:
        yaml_unsafe = re.compile(r"\byaml\.load\s*\(")
        direct_torch_load = re.compile(r"\btorch\.load\s*\(")
        for folder in ("sarych", "scripts"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(yaml_unsafe.search(text), f"Unsafe yaml.load in {path}")
                if path.resolve() != (ROOT / "sarych" / "checkpoint.py").resolve():
                    self.assertIsNone(
                        direct_torch_load.search(text),
                        f"Direct torch.load() found outside sarych/checkpoint.py in {path}",
                    )

    def test_github_workflows_pin_actions_to_40_char_shas(self) -> None:
        wf_dir = ROOT / ".github" / "workflows"
        wf_files = sorted(wf_dir.glob("*.yml"))
        self.assertGreaterEqual(len(wf_files), 3)
        sha_ref = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
        for wf in wf_files:
            data = yaml.safe_load(wf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertEqual(data.get("permissions"), {"contents": "read"}, f"Missing least-privilege permissions in {wf}")
            for job in data.get("jobs", {}).values():
                for step in job.get("steps", []):
                    uses = step.get("uses")
                    if uses:
                        self.assertRegex(uses, sha_ref, f"Unpinned GitHub Action in {wf}: {uses}")

    def test_all_yaml_configs_have_valid_model_and_train_settings(self) -> None:
        config_files = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(config_files), 4)
        for cfg_path in config_files:
            cfg = load_yaml_config(cfg_path)
            model = cfg["model"]
            train = cfg["train"]
            self.assertGreater(model["vocab_size"], 0)
            self.assertLessEqual(model["vocab_size"], 65535)
            self.assertGreater(model["block_size"], 0)
            self.assertGreater(model["n_layer"], 0)
            self.assertGreater(model["n_head"], 0)
            self.assertEqual(model["n_embd"] % model["n_head"], 0, f"Bad head divisibility in {cfg_path}")
            self.assertEqual((model["n_embd"] // model["n_head"]) % 2, 0, f"Odd head_dim in {cfg_path}")
            self.assertGreater(train["micro_batch_size"], 0)
            self.assertGreater(train["grad_accumulation_steps"], 0)
            self.assertGreater(train["eval_iters"], 0)
            self.assertGreater(train["log_every"], 0)
            self.assertGreater(train["eval_every"], 0)
            self.assertGreater(train["sample_every"], 0)
            self.assertGreater(train["checkpoint_every"], 0)


class TestPurePythonHardeningFixes(unittest.TestCase):
    def test_apply_cli_overrides_does_not_mutate_input(self) -> None:
        original = load_yaml_config(ROOT / "configs" / "v0_1_synthetic_sanity.yaml")
        orig_run_dir = original["paths"]["run_dir"]
        updated = apply_cli_overrides(original, resume=False, max_steps=7, device="cpu", run_dir="/tmp/sarych-test")
        self.assertEqual(original["paths"]["run_dir"], orig_run_dir)
        self.assertFalse(updated["train"]["resume"])
        self.assertEqual(updated["train"]["max_steps"], 7)
        self.assertEqual(updated["train"]["device"], "cpu")
        self.assertTrue(updated["paths"]["checkpoint_dir"].endswith("checkpoints"))

    def test_throughput_meter_respects_initial_tokens_on_resume(self) -> None:
        with self.assertRaises(ValueError):
            ThroughputMeter(initial_tokens=-1)
        meter = ThroughputMeter(initial_tokens=10_000)
        tps, elapsed = meter.update(10_000)
        self.assertEqual(tps, 0.0)
        self.assertGreaterEqual(elapsed, 0.0)
        tps2, _ = meter.update(10_100)
        self.assertGreater(tps2, 0.0)

    def test_validate_scored_sft_row_rejects_booleans_and_non_finite(self) -> None:
        base = {
            "id": "sc_1",
            "example_id": "ex_1",
            "scores": {"safety": 5, "coherence": 4.5},
            "judge": {"model": "test"},
        }
        self.assertTrue(validate_scored_sft_row(base).ok)
        for bad_val in (True, False, float("nan"), float("inf"), float("-inf")):
            bad = {**base, "scores": {"safety": bad_val}}
            res = validate_scored_sft_row(bad)
            self.assertFalse(res.ok, f"Should reject score value {bad_val!r}")
            self.assertEqual(res.reason, "invalid_score_value")

    def test_sft_validation_dedup_and_stratified_split(self) -> None:
        row = {
            "id": "ex_1",
            "source": "unit_test",
            "task_type": "simple_qa",
            "instruction": "What color is a ripe yellow banana?",
            "input": "",
            "output": (
                "A ripe banana is usually yellow on the outside and soft on the inside. "
                "Children often eat bananas for breakfast or pack one for a healthy snack."
            ),
            "language": "en",
            "metadata": {},
        }
        self.assertTrue(validate_raw_sft_row(row).ok)
        self.assertTrue(_passes_content_filters(row).ok)
        self.assertEqual(
            format_instruct_prompt("Hello", "World"),
            "<|user|>\nHello\n\nWorld\n\n<|assistant|>\n",
        )
        self.assertTrue(format_sft_text(row).endswith("<|endoftext|>"))

        seen_fast: set[frozenset[str]] = set()
        self.assertFalse(_is_near_duplicate_instruction(row, seen_fast))
        seen_fast.add(frozenset(["what", "color", "is", "a", "ripe", "yellow", "banana"]))
        self.assertTrue(_is_near_duplicate_instruction(row, seen_fast))
        self.assertTrue(_is_near_duplicate_instruction(row, [set(["what", "color", "is", "a", "ripe", "yellow", "banana"])]))

        scores = {"ex_1": {"scores": {"safety": 4, "coherence": 5}}}
        self.assertEqual(_passes_score_filter(row, scores).reason, "score_safety_below_5")

        rows = [
            {**row, "id": f"id_{i}", "task_type": "simple_qa" if i < 4 else "dialogue"}
            for i in range(8)
        ]
        train1, val1 = _split_stratified(rows, val_ratio=0.25, seed=42)
        train2, val2 = _split_stratified(rows, val_ratio=0.25, seed=42)
        self.assertEqual(train1, train2)
        self.assertEqual(val1, val2)
        self.assertEqual(len(val1), 2)

    def test_instruction_lite_factory_survives_malformed_jsonl_and_validates_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            seeds_path = tmp / "seeds.jsonl"
            seeds_path.write_text(
                json.dumps(
                    {
                        "id": "instr_lite_seed_000001",
                        "category": "simple_qa",
                        "instruction_template": "Answer about {topic}.",
                        "topic": "banana color",
                        "constraints": {},
                        "expected_output_style": "Direct answer.",
                        "forbidden_terms": [],
                        "metadata": {},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            factory_dir = tmp / "factory"
            with self.assertRaises(ValueError):
                prepare_shards(seeds_path=seeds_path, out_dir=factory_dir, shard_size=0)

            prepare_shards(seeds_path=seeds_path, out_dir=factory_dir, shard_size=1, seed=1)
            raw_dir = factory_dir / "shards" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            valid_row = {
                "id": "ok_1",
                "seed_id": "instr_lite_seed_000001",
                "source": "fixture",
                "task_type": "simple_qa",
                "instruction": "What color is a banana?",
                "input": "",
                "output": "A banana is usually yellow.",
                "language": "en",
                "metadata": {"category": "simple_qa"},
            }
            (raw_dir / "shard_0001.jsonl").write_text(
                json.dumps(valid_row) + "\n{broken json line\n",
                encoding="utf-8",
            )

            summary = validate_shards(factory_dir=factory_dir)
            self.assertEqual(summary["total_input_rows"], 2)
            self.assertEqual(summary["total_accepted"], 1)
            self.assertEqual(summary["rejection_reasons"].get("invalid_json"), 1)

            with self.assertRaises(ValueError):
                make_repair_pack(factory_dir=factory_dir, max_per_shard=0)
            with self.assertRaises(ValueError):
                make_repair_pack(factory_dir=factory_dir, round_number=0)

            repair_manifest = make_repair_pack(factory_dir=factory_dir, max_per_shard=10, round_number=1)
            self.assertEqual(repair_manifest["total_repair_seeds"], 1)

            repair_raw = factory_dir / "repairs" / "round_1" / "raw"
            repair_raw.mkdir(parents=True, exist_ok=True)
            (repair_raw / "repair_shard_0001.jsonl").write_text("{still bad json\n", encoding="utf-8")
            repair_summary = validate_repairs(factory_dir=factory_dir, round_number=1)
            self.assertEqual(repair_summary["total_input_rows"], 1)
            self.assertEqual(repair_summary["total_accepted"], 0)

            with self.assertRaises(ValueError):
                audit_sample(input_path=seeds_path, out_path=tmp / "audit.md", per_category=-1)

    def test_download_tinystories_enforces_https_and_handles_empty_and_416(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "file.txt"
            with self.assertRaises(ValueError):
                _download("http://example.com/file.txt", out)
            with self.assertRaises(ValueError):
                _download("file:///etc/passwd", out)

            class EmptyResponse(io.BytesIO):
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with mock.patch("urllib.request.urlopen", return_value=EmptyResponse(b"")):
                with self.assertRaises(RuntimeError) as ctx:
                    _download("https://example.com/file.txt", out)
                self.assertIn("empty payload", str(ctx.exception))
                self.assertFalse(out.exists())

            part = out.with_suffix(".txt.part")
            part.write_bytes(b"stale partial bytes")
            http_416 = urllib.error.HTTPError("https://example.com/file.txt", 416, "Range Not Satisfiable", {}, None)
            with mock.patch("urllib.request.urlopen", side_effect=http_416):
                with self.assertRaises(RuntimeError) as ctx:
                    _download("https://example.com/file.txt", out)
                self.assertIn("416", str(ctx.exception))
                self.assertFalse(part.exists())

    def test_compare_evals_missing_dir_files_and_strict_eval_empty_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_dir = Path(tmpdir) / "empty"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                compare_eval_dirs(
                    eval_dirs=[empty_dir],
                    out_md=Path(tmpdir) / "cmp.md",
                    out_json=Path(tmpdir) / "cmp.json",
                )

        res = strict_score_output(
            prompt_id="A001",
            category="identity_chat",
            prompt="Hi, who are you?",
            output="   ",
        )
        self.assertIn("non_answer", res["flags"])
        self.assertEqual(res["score"], 0)

    def test_external_default_and_env_report(self) -> None:
        with mock.patch.dict(os.environ, {"SARYCH_SFT_DIR": "/tmp/custom-sft"}, clear=False):
            path = _external_default("raw/test.jsonl")
            self.assertEqual(Path(path), Path("/tmp/custom-sft/raw/test.jsonl"))
        report = collect_env_report()
        self.assertIn("SARYCH-LM environment report", report)
        self.assertIn("Python:", report)


if __name__ == "__main__":
    unittest.main()
