from __future__ import annotations

import os
import random
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sarych.utils import ensure_dir, get_git_commit


def _serialize_python_rng_state(state: tuple[Any, ...]) -> tuple[int, tuple[int, ...], float | None]:
    version, internal_state, gauss_next = state
    return (int(version), tuple(int(v) for v in internal_state), gauss_next)


def _deserialize_python_rng_state(value: Any) -> tuple[int, tuple[int, ...], float | None]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise TypeError("python_random RNG state must be a 3-element tuple or list.")
    version, internal_state, gauss_next = value
    return (int(version), tuple(int(v) for v in internal_state), gauss_next)


def _serialize_numpy_rng_state(state: tuple[Any, ...]) -> dict[str, Any]:
    bit_generator, keys, pos, has_gauss, cached_gaussian = state
    return {
        "bit_generator": str(bit_generator),
        "keys": [int(v) for v in np.asarray(keys, dtype=np.uint32).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _deserialize_numpy_rng_state(value: Any) -> tuple[str, np.ndarray, int, int, float]:
    if isinstance(value, dict):
        return (
            str(value["bit_generator"]),
            np.asarray(value["keys"], dtype=np.uint32),
            int(value["pos"]),
            int(value["has_gauss"]),
            float(value["cached_gaussian"]),
        )
    if isinstance(value, (tuple, list)) and len(value) == 5:
        bit_generator, keys, pos, has_gauss, cached_gaussian = value
        return (
            str(bit_generator),
            np.asarray(keys, dtype=np.uint32),
            int(pos),
            int(has_gauss),
            float(cached_gaussian),
        )
    raise TypeError("numpy_random RNG state must be a serialized dict or 5-element tuple.")


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random": _serialize_python_rng_state(random.getstate()),
        "numpy_random": _serialize_numpy_rng_state(np.random.get_state()),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _as_cpu_byte_tensor(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.dtype != torch.uint8:
            tensor = tensor.to(dtype=torch.uint8)
        return tensor.cpu().contiguous()
    try:
        return torch.as_tensor(value, dtype=torch.uint8, device="cpu").contiguous()
    except Exception as exc:
        raise TypeError(f"{name} must be convertible to a CPU torch.uint8 ByteTensor.") from exc


def restore_rng_state(state: dict[str, Any] | None, *, strict: bool = True) -> None:
    if not state:
        return
    try:
        random.setstate(_deserialize_python_rng_state(state["python_random"]))
        np.random.set_state(_deserialize_numpy_rng_state(state["numpy_random"]))
        torch.set_rng_state(_as_cpu_byte_tensor(state["torch_cpu"], name="torch_cpu RNG state"))
        if torch.cuda.is_available() and "torch_cuda" in state:
            cuda_states = [
                _as_cpu_byte_tensor(cuda_state, name=f"torch_cuda RNG state {index}")
                for index, cuda_state in enumerate(state["torch_cuda"])
            ]
            if len(cuda_states) != torch.cuda.device_count():
                raise RuntimeError(
                    f"Checkpoint contains {len(cuda_states)} CUDA RNG state(s), "
                    f"but {torch.cuda.device_count()} CUDA device(s) are visible."
                )
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception as exc:
        message = (
            "Failed to restore checkpoint RNG state. This makes resumed training nondeterministic. "
            "Set train.strict_rng_restore=false only when you intentionally accept this."
        )
        if strict:
            raise RuntimeError(message) from exc
        warnings.warn(f"{message} Original error: {exc}", RuntimeWarning, stacklevel=2)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(source_path: Path, target_path: Path) -> None:
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source_path, tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_checkpoint(
    *,
    checkpoint_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler_state: dict[str, Any] | None,
    step: int,
    best_val_loss: float | None,
    config: dict[str, Any],
    parameter_count: int,
    is_best: bool = False,
    environment: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
    write_step_file: bool = True,
    write_latest: bool = True,
) -> Path:
    checkpoint_dir = ensure_dir(checkpoint_dir)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler_state or {},
        "step": int(step),
        "best_val_loss": best_val_loss,
        "config": config,
        "rng_state": _rng_state(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "parameter_count": int(parameter_count),
        "environment": environment or {},
        "extra_state": extra_state or {},
    }
    if not write_step_file:
        best_path = checkpoint_dir / "checkpoint_best.pt"
        _atomic_torch_save(payload, best_path)
        return best_path

    step_path = checkpoint_dir / f"checkpoint_step_{step:07d}.pt"
    latest_path = checkpoint_dir / "checkpoint_latest.pt"
    _atomic_torch_save(payload, step_path)
    if write_latest:
        _atomic_copy(step_path, latest_path)
    if is_best:
        _atomic_copy(step_path, checkpoint_dir / "checkpoint_best.pt")
    return step_path


def latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    path = Path(checkpoint_dir) / "checkpoint_latest.pt"
    return path if path.exists() else None


def load_checkpoint_file(
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
    allow_unsafe_legacy: bool = False,
) -> dict[str, Any]:
    path = Path(checkpoint_path)
    if not weights_only:
        if not allow_unsafe_legacy:
            raise ValueError(
                "Refusing unsafe torch.load(..., weights_only=False) without allow_unsafe_legacy=True."
            )
        warnings.warn(
            f"Loading legacy checkpoint {path} with weights_only=False. Only do this for trusted files.",
            RuntimeWarning,
            stacklevel=2,
        )
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    else:
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        except Exception as exc:
            if not allow_unsafe_legacy:
                raise RuntimeError(
                    f"Failed to safely load checkpoint {path} with weights_only=True. "
                    "If this is a trusted legacy checkpoint saved before v0.4.5, pass allow_unsafe_legacy=True "
                    "or --allow-unsafe-checkpoint."
                ) from exc
            warnings.warn(
                f"Falling back to weights_only=False for legacy checkpoint {path}. Only do this for trusted files.",
                RuntimeWarning,
                stacklevel=2,
            )
            checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint payload must be a mapping: {path}")
    return checkpoint


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    strict_rng_restore: bool = True,
    weights_only: bool = True,
    allow_unsafe_legacy: bool = False,
) -> dict[str, Any]:
    checkpoint = load_checkpoint_file(
        checkpoint_path,
        map_location=map_location,
        weights_only=weights_only,
        allow_unsafe_legacy=allow_unsafe_legacy,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng:
        restore_rng_state(checkpoint.get("rng_state"), strict=strict_rng_restore)
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
    allow_unsafe_legacy: bool = False,
) -> tuple[Any, dict[str, Any]]:
    from sarych.config import model_config_from_dict
    from sarych.model import SarychLM

    checkpoint = load_checkpoint_file(
        checkpoint_path,
        map_location=map_location,
        weights_only=weights_only,
        allow_unsafe_legacy=allow_unsafe_legacy,
    )
    if "config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing 'config' or 'model_state_dict'.")
    model = SarychLM(model_config_from_dict(checkpoint["config"])).to(map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint
