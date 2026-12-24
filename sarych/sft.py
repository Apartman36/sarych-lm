from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import torch
except ImportError:  # pragma: no cover - optional in pure-Python environments
    torch = None  # type: ignore[assignment]

from sarych.utils import ensure_dir, get_git_commit

if TYPE_CHECKING:
    import torch as torch_types
    from sarych.tokenizer_bpe import SarychBPETokenizer

USER_MARKER = "<|user|>"
ASSISTANT_MARKER = "<|assistant|>"
EOT_TOKEN = "<|endoftext|>"
IGNORE_INDEX = -100

ALLOWED_SFT_TASK_TYPES = {
    "story_writing",
    "story_continuation",
    "explanation_for_children",
    "simple_qa",
    "dialogue",
    "summarization",
    "simple_reasoning",
    "structured_output",
    "creative_generation",
}

REQUIRED_RAW_FIELDS = {"id", "source", "task_type", "instruction", "input", "output", "language", "metadata"}
REJECT_FILES = {
    "malformed": "malformed.jsonl",
    "filtered": "filtered.jsonl",
    "duplicates": "duplicates.jsonl",
    "too_long": "too_long.jsonl",
}


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class SFTFeatures:
    input_ids: list[int]
    labels: list[int]


def validate_raw_sft_row(row: Any) -> ValidationResult:
    if not isinstance(row, dict):
        return ValidationResult(False, "not_object")
    missing = sorted(REQUIRED_RAW_FIELDS - set(row))
    if missing:
        return ValidationResult(False, "missing_fields", ",".join(missing))
    if row["task_type"] not in ALLOWED_SFT_TASK_TYPES:
        return ValidationResult(False, "invalid_task_type")
    if row["language"] != "en":
        return ValidationResult(False, "invalid_language")
    if not isinstance(row["instruction"], str) or not row["instruction"].strip():
        return ValidationResult(False, "empty_instruction")
    if not isinstance(row["input"], str):
        return ValidationResult(False, "invalid_input")
    if not isinstance(row["output"], str) or not row["output"].strip():
        return ValidationResult(False, "empty_output")
    if not isinstance(row["metadata"], dict):
        return ValidationResult(False, "invalid_metadata")
    return ValidationResult(True)


def validate_scored_sft_row(row: Any) -> ValidationResult:
    if not isinstance(row, dict):
        return ValidationResult(False, "not_object")
    for field in ("id", "example_id", "scores", "judge"):
        if field not in row:
            return ValidationResult(False, "missing_fields", field)
    if not isinstance(row["scores"], dict):
        return ValidationResult(False, "invalid_scores")
    for name, value in row["scores"].items():
        if not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
            return ValidationResult(False, "invalid_score_value")
        if not math.isfinite(float(value)):
            return ValidationResult(False, "invalid_score_value")
    if not isinstance(row["judge"], dict):
        return ValidationResult(False, "invalid_judge")
    return ValidationResult(True)


def format_instruct_prompt(instruction: str, input_text: str = "") -> str:
    body = instruction.strip()
    cleaned_input = input_text.strip()
    if cleaned_input:
        body = f"{body}\n\n{cleaned_input}"
    return f"{USER_MARKER}\n{body}\n\n{ASSISTANT_MARKER}\n"


def format_sft_text(row: dict[str, Any], *, include_output: bool = True) -> str:
    prompt = format_instruct_prompt(str(row["instruction"]), str(row.get("input", "")))
    if not include_output:
        return prompt
    return prompt + str(row["output"]).strip() + EOT_TOKEN


def build_sft_features(row: dict[str, Any], tokenizer: SarychBPETokenizer, *, max_seq_len: int) -> SFTFeatures:
    prompt_ids = tokenizer.encode(format_sft_text(row, include_output=False))
    output_ids = tokenizer.encode(str(row["output"]).strip() + EOT_TOKEN)
    if not prompt_ids:
        raise ValueError(f"SFT example {row.get('id', '<unknown>')} produced an empty prompt.")
    if not output_ids:
        raise ValueError(f"SFT example {row.get('id', '<unknown>')} produced an empty output.")
    input_ids = prompt_ids + output_ids[:-1]
    if len(input_ids) > max_seq_len:
        raise ValueError(f"SFT example {row.get('id', '<unknown>')} has {len(input_ids)} tokens; max is {max_seq_len}.")
    labels = [IGNORE_INDEX] * (len(prompt_ids) - 1) + output_ids
    return SFTFeatures(input_ids=input_ids, labels=labels)


class SFTJsonlDataset:
    def __init__(
        self,
        path: str | Path,
        tokenizer: SarychBPETokenizer,
        *,
        max_seq_len: int,
        seed: int = 1337,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)
        self.pad_id = tokenizer.token_to_id("<|pad|>")
        if self.pad_id is None:
            self.pad_id = tokenizer.token_to_id(EOT_TOKEN) or 0
        self.examples = self._load_examples()
        if not self.examples:
            raise ValueError(f"SFT dataset has no usable examples: {self.path}")

    def _load_examples(self) -> list[SFTFeatures]:
        examples: list[SFTFeatures] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                validation = validate_raw_sft_row(row)
                if not validation.ok:
                    raise ValueError(f"Invalid SFT row in {self.path}:{line_number}: {validation.reason}")
                examples.append(build_sft_features(row, self.tokenizer, max_seq_len=self.max_seq_len))
        return examples

    def state_dict(self) -> dict[str, Any]:
        return {"rng_state": self.rng.getstate()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state and "rng_state" in state:
            self.rng.setstate(state["rng_state"])

    def get_batch(self, *, batch_size: int, device: torch_types.device) -> tuple[torch_types.Tensor, torch_types.Tensor]:
        if torch is None:
            raise RuntimeError("PyTorch is required for SFTJsonlDataset.get_batch().")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        input_batch: list[list[int]] = []
        label_batch: list[list[int]] = []
        for _ in range(batch_size):
            features = self.examples[self.rng.randrange(len(self.examples))]
            input_ids = features.input_ids[: self.max_seq_len]
            labels = features.labels[: self.max_seq_len]
            pad_count = self.max_seq_len - len(input_ids)
            input_batch.append(input_ids + [self.pad_id] * pad_count)
            label_batch.append(labels + [IGNORE_INDEX] * pad_count)
        x = torch.tensor(input_batch, dtype=torch.long, device=device)
        y = torch.tensor(label_batch, dtype=torch.long, device=device)
        return x, y


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    rows: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append((line.rstrip("\n"), f"line_{line_number}:json_decode:{exc.msg}"))
                continue
            rows.append(row)
    return rows, errors


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))


def _printable_ascii_ok(text: str) -> bool:
    if not text:
        return False
    printable = set(string.printable)
    printable_ratio = sum(ch in printable or ch.isspace() for ch in text) / len(text)
    ascii_ratio = sum(ord(ch) < 128 for ch in text) / len(text)
    return printable_ratio >= 0.98 and ascii_ratio >= 0.90


def _has_repeated_exact_sentence(text: str) -> bool:
    sentences = [s.strip().lower() for s in re.split(r"[.!?]+", text) if s.strip()]
    return len(sentences) != len(set(sentences))


def _has_obvious_loop(words: list[str]) -> bool:
    if len(words) < 12:
        return False
    for width in (2, 3, 4):
        seen: Counter[tuple[str, ...]] = Counter(tuple(words[i : i + width]) for i in range(0, len(words) - width + 1))
        if seen and max(seen.values()) >= 5:
            return True
    return False


def _passes_content_filters(
    row: dict[str, Any],
    *,
    is_replay: bool = False,
    disable_replay_low_diversity_filter: bool = False,
) -> ValidationResult:
    instruction = str(row["instruction"])
    output = str(row["output"])
    if not is_replay and _word_count(instruction) < 4:
        return ValidationResult(False, "instruction_too_short")
    output_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", output.lower())
    if len(output_words) < 20:
        return ValidationResult(False, "output_too_short")
    if not _printable_ascii_ok(instruction + "\n" + str(row.get("input", "")) + "\n" + output):
        return ValidationResult(False, "not_english_printable")
    if _has_repeated_exact_sentence(output):
        return ValidationResult(False, "repeated_sentence")
    if len(output_words) >= 20:
        unique_ratio = len(set(output_words)) / len(output_words)
        if is_replay and disable_replay_low_diversity_filter:
            if unique_ratio < 0.08:
                return ValidationResult(False, "extremely_low_unique_word_ratio")
        elif is_replay:
            if unique_ratio < 0.15:
                return ValidationResult(False, "low_unique_word_ratio")
        elif unique_ratio < 0.25:
            return ValidationResult(False, "low_unique_word_ratio")
    if _has_obvious_loop(output_words):
        return ValidationResult(False, "obvious_loop")
    return ValidationResult(True)


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _dedup_key(row: dict[str, Any]) -> str:
    normalized = _normalize_for_dedup(str(row["instruction"])) + "\n" + _normalize_for_dedup(str(row["output"]))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _row_category(row: dict[str, Any]) -> str:
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        category = metadata.get("category")
        if isinstance(category, str) and category.strip():
            return category.strip()
    return "UNKNOWN"


def _output_dedup_key(row: dict[str, Any]) -> str:
    normalized = _normalize_for_dedup(str(row["output"]))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _instruction_tokens(row: dict[str, Any]) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z]+", str(row["instruction"]).lower()))


def _is_near_duplicate_instruction(
    row: dict[str, Any],
    seen_instructions: set[frozenset[str]] | list[set[str]],
) -> bool:
    tokens = _instruction_tokens(row)
    if len(tokens) < 4:
        return False
    if isinstance(seen_instructions, set):
        return tokens in seen_instructions
    for seen in seen_instructions:
        union = tokens | seen
        if union and len(tokens & seen) / len(union) >= 1.0:
            return True
    return False


def _read_scores(scored_path: str | Path | None) -> dict[str, dict[str, Any]]:
    if scored_path is None:
        return {}
    path = Path(scored_path)
    if not path.exists():
        return {}
    rows, _ = _read_jsonl(path)
    scores: dict[str, dict[str, Any]] = {}
    for row in rows:
        if validate_scored_sft_row(row).ok:
            scores[str(row["example_id"])] = row
    return scores


def _passes_score_filter(row: dict[str, Any], scores_by_example_id: dict[str, dict[str, Any]]) -> ValidationResult:
    score_row = scores_by_example_id.get(str(row["id"]))
    if score_row is None:
        return ValidationResult(True)
    scores = score_row["scores"]
    safety = scores.get("safety")
    if safety is not None and safety != 5:
        return ValidationResult(False, "score_safety_below_5")
    values = [float(value) for value in scores.values()]
    if not values:
        return ValidationResult(False, "score_missing_values")
    if all(value >= 4.0 for value in values) or (sum(values) / len(values) >= 4.0):
        return ValidationResult(True)
    return ValidationResult(False, "score_below_threshold")


def _reject_record(row: Any, reason: str, detail: str | None = None) -> dict[str, Any]:
    if isinstance(row, dict):
        source = row.get("source")
        task_type = row.get("task_type")
        row_id = row.get("id")
    else:
        source = None
        task_type = None
        row_id = None
    return {
        "reason": reason,
        "detail": detail,
        "source": source,
        "task_type": task_type,
        "id": row_id,
        "record": row,
    }


def _split_stratified(rows: list[dict[str, Any]], *, val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["task_type"])].append(row)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for task_type in sorted(grouped):
        group = list(grouped[task_type])
        rng.shuffle(group)
        if len(group) <= 1 or val_ratio <= 0:
            val_count = 0
        else:
            val_count = min(len(group) - 1, max(1, round(len(group) * val_ratio)))
        val_rows.extend(group[:val_count])
        train_rows.extend(group[val_count:])
    train_rows.sort(key=lambda row: str(row["id"]))
    val_rows.sort(key=lambda row: str(row["id"]))
    return train_rows, val_rows


def _category_distribution(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    distribution: dict[str, dict[str, int]] = {}
    for task_type in sorted(ALLOWED_SFT_TASK_TYPES):
        train_count = sum(1 for row in train_rows if row["task_type"] == task_type)
        val_count = sum(1 for row in val_rows if row["task_type"] == task_type)
        if train_count or val_count:
            distribution[task_type] = {"train": train_count, "val": val_count, "total": train_count + val_count}
    return distribution


def build_sft_splits(
    *,
    raw_path: str | Path,
    scored_path: str | Path | None,
    tokenizer_path: str | Path,
    train_path: str | Path,
    val_path: str | Path,
    rejected_dir: str | Path,
    val_ratio: float,
    seed: int,
    max_seq_len: int,
    manifest_path: str | Path | None = None,
    replay_source_prefix: str = "tinystories_replay",
    keep_replay_duplicates: bool = False,
    replay_dedup_mode: str = "output_hash",
    disable_replay_low_diversity_filter: bool = False,
    trusted_source_prefixes: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if replay_dedup_mode not in {"output_hash", "none"}:
        raise ValueError(f"Unsupported replay_dedup_mode: {replay_dedup_mode}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0.0, 1.0).")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive.")

    from sarych.tokenizer_bpe import SarychBPETokenizer

    raw_path = Path(raw_path)
    tokenizer_path = Path(tokenizer_path)
    train_path = Path(train_path)
    val_path = Path(val_path)
    rejected_dir = ensure_dir(rejected_dir)
    manifest_path = Path(manifest_path) if manifest_path is not None else None

    tokenizer = SarychBPETokenizer.from_file(tokenizer_path)
    rows, parse_errors = _read_jsonl(raw_path)
    scores_by_example_id = _read_scores(scored_path)
    trusted_source_prefixes = list(trusted_source_prefixes or [])

    rejected: dict[str, list[dict[str, Any]]] = {key: [] for key in REJECT_FILES}
    accepted: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_trusted_ids: set[str] = set()
    seen_replay_output_hashes: set[str] = set()
    seen_instruction_sets: set[frozenset[str]] = set()
    accepted_by_source: Counter[str] = Counter()
    rejected_by_source: Counter[str] = Counter()
    accepted_by_task_type: Counter[str] = Counter()
    rejected_by_task_type: Counter[str] = Counter()
    accepted_by_category: Counter[str] = Counter()
    rejected_by_category: Counter[str] = Counter()
    rejected_reason_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    rejected_reason_by_task_type: dict[str, Counter[str]] = defaultdict(Counter)
    rejected_reason_by_category: dict[str, Counter[str]] = defaultdict(Counter)
    trusted_source_rows_seen = 0
    trusted_source_rows_accepted = 0
    trusted_source_rejection_reasons: Counter[str] = Counter()

    def is_trusted_source(row: dict[str, Any]) -> bool:
        source = str(row.get("source", ""))
        return any(source.startswith(prefix) for prefix in trusted_source_prefixes)

    def reject(category: str, row: Any, reason: str, detail: str | None = None) -> None:
        rejected[category].append(_reject_record(row, reason, detail))
        if isinstance(row, dict):
            source = str(row.get("source", "UNKNOWN"))
            task_type = str(row.get("task_type", "UNKNOWN"))
            row_category = _row_category(row)
        else:
            source = "UNKNOWN"
            task_type = "UNKNOWN"
            row_category = "UNKNOWN"
        rejected_by_source[source] += 1
        rejected_by_task_type[task_type] += 1
        rejected_by_category[row_category] += 1
        rejected_reason_by_source[source][category] += 1
        rejected_reason_by_task_type[task_type][category] += 1
        rejected_reason_by_category[row_category][category] += 1
        if isinstance(row, dict) and is_trusted_source(row):
            trusted_source_rejection_reasons[category] += 1

    for raw_line, detail in parse_errors:
        reject("malformed", raw_line, "json_decode_error", detail)

    for row in rows:
        is_trusted = isinstance(row, dict) and is_trusted_source(row)
        if is_trusted:
            trusted_source_rows_seen += 1
        structural = validate_raw_sft_row(row)
        if not structural.ok:
            reject("malformed", row, structural.reason or "malformed", structural.detail)
            continue

        is_replay = str(row["source"]).startswith(replay_source_prefix)
        is_trusted = is_trusted_source(row)

        try:
            build_sft_features(row, tokenizer, max_seq_len=max_seq_len)
        except ValueError as exc:
            reject("too_long", row, "too_long", str(exc))
            continue

        if not is_trusted:
            content = _passes_content_filters(
                row,
                is_replay=is_replay,
                disable_replay_low_diversity_filter=disable_replay_low_diversity_filter,
            )
            if not content.ok:
                reject("filtered", row, content.reason or "filtered", content.detail)
                continue

        replay_key: str | None = None
        key: str | None = None
        if is_replay and keep_replay_duplicates:
            if replay_dedup_mode == "output_hash":
                replay_key = _output_dedup_key(row)
                if replay_key in seen_replay_output_hashes:
                    reject("duplicates", row, "duplicate")
                    continue
        else:
            key = _dedup_key(row)
            duplicate_id = is_trusted and str(row["id"]) in seen_trusted_ids
            near_duplicate = (not is_trusted) and _is_near_duplicate_instruction(row, seen_instruction_sets)
            if key in seen_hashes or duplicate_id or near_duplicate:
                reject("duplicates", row, "duplicate")
                continue

        score_result = _passes_score_filter(row, scores_by_example_id)
        if not score_result.ok:
            reject("filtered", row, score_result.reason or "score_filtered", score_result.detail)
            continue

        if is_replay and keep_replay_duplicates:
            if replay_key is not None:
                seen_replay_output_hashes.add(replay_key)
        else:
            if key is not None:
                seen_hashes.add(key)
            if is_trusted:
                seen_trusted_ids.add(str(row["id"]))
            else:
                instr_tokens = _instruction_tokens(row)
                if len(instr_tokens) >= 4:
                    seen_instruction_sets.add(instr_tokens)
        accepted_by_source[str(row["source"])] += 1
        accepted_by_task_type[str(row["task_type"])] += 1
        accepted_by_category[_row_category(row)] += 1
        if is_trusted:
            trusted_source_rows_accepted += 1
        accepted.append(row)

    train_rows, val_rows = _split_stratified(accepted, val_ratio=val_ratio, seed=seed)
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)
    for reject_type, filename in REJECT_FILES.items():
        _write_jsonl(rejected_dir / filename, rejected[reject_type])

    manifest = {
        "input_paths": {
            "raw_path": str(raw_path),
            "scored_path": str(scored_path) if scored_path is not None else None,
        },
        "output_paths": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "rejected_dir": str(rejected_dir),
        },
        "total_raw_rows": len(rows) + len(parse_errors),
        "accepted_rows": len(accepted),
        "rejected_counts": {key: len(value) for key, value in rejected.items()},
        "accepted_by_source": dict(sorted(accepted_by_source.items())),
        "rejected_by_source": dict(sorted(rejected_by_source.items())),
        "accepted_by_task_type": dict(sorted(accepted_by_task_type.items())),
        "rejected_by_task_type": dict(sorted(rejected_by_task_type.items())),
        "accepted_by_category": dict(sorted(accepted_by_category.items())),
        "rejected_by_category": dict(sorted(rejected_by_category.items())),
        "rejected_reason_by_source": {
            source: dict(sorted(counts.items())) for source, counts in sorted(rejected_reason_by_source.items())
        },
        "rejection_reasons_by_source": {
            source: dict(sorted(counts.items())) for source, counts in sorted(rejected_reason_by_source.items())
        },
        "rejection_reasons_by_task_type": {
            task_type: dict(sorted(counts.items())) for task_type, counts in sorted(rejected_reason_by_task_type.items())
        },
        "rejection_reasons_by_category": {
            category: dict(sorted(counts.items())) for category, counts in sorted(rejected_reason_by_category.items())
        },
        "trusted_source_policy_active": bool(trusted_source_prefixes),
        "trusted_source_prefixes": trusted_source_prefixes,
        "trusted_source_rows_seen": trusted_source_rows_seen,
        "trusted_source_rows_accepted": trusted_source_rows_accepted,
        "trusted_source_rows_rejected": trusted_source_rows_seen - trusted_source_rows_accepted,
        "trusted_source_rejection_reasons": dict(sorted(trusted_source_rejection_reasons.items())),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "category_distribution": _category_distribution(train_rows, val_rows),
        "tokenizer_path": str(tokenizer_path),
        "max_sequence_length": max_seq_len,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "seed": seed,
        "val_ratio": val_ratio,
    }
    if manifest_path is not None:
        ensure_dir(manifest_path.parent)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
