from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in pure-Python environments
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - optional in pure-Python environments
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as torch_types


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for this operation.")
    return torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def choose_device(requested: str = "auto") -> torch_types.device:
    torch_mod = _require_torch()
    if requested == "auto":
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    device = torch_mod.device(requested)
    if device.type == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def choose_dtype(device: torch_types.device, requested: str = "auto") -> tuple[torch_types.dtype, bool]:
    torch_mod = _require_torch()
    if requested == "auto":
        if device.type == "cuda" and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16, True
        return torch_mod.float32, False
    normalized = requested.lower()
    if normalized in {"bf16", "bfloat16"}:
        if device.type != "cuda" or not torch_mod.cuda.is_bf16_supported():
            raise RuntimeError("BF16 was requested, but CUDA BF16 support is unavailable.")
        return torch_mod.bfloat16, True
    if normalized in {"fp32", "float32"}:
        return torch_mod.float32, False
    raise ValueError(f"Unsupported dtype setting: {requested}")


def get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.getcwd(),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def detach_for_json(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.ndim == 0 else value.detach().cpu().tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    return value
