"""SD3.5 integration guard and local-config readers.

torch / diffusers are imported lazily and only after validate_local_path().
No scheduler hyper-parameter is hard-coded: read it from the local config.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from collections.abc import Mapping
from typing import Any

__all__ = [
    "validate_local_path",
    "read_scheduler_config",
    "read_shift_fields",
    "build_plan",
    "build_pipeline",
]


def _as_path_string(local_path) -> str:
    if local_path is None:
        raise ValueError("local_path 不能为空：SD3.5 权重必须给本地目录")
    try:
        raw = os.fspath(local_path)
    except TypeError as exc:
        raise ValueError(f"local_path 不支持的类型: {type(local_path).__name__}") from exc
    if isinstance(raw, bytes):
        raw = raw.decode()
    text = str(raw).strip()
    if not text:
        raise ValueError("local_path 不能为空：SD3.5 权重必须给本地目录")
    return text


def validate_local_path(local_path) -> Path:
    """Return Path for an existing local directory; reject remote repo ids.

    A HuggingFace repo id (for example stabilityai/stable-diffusion-3.5-large),
    a URL, a missing path, or a non-directory path all raise ValueError.
    This must be called BEFORE importing torch/diffusers.
    """
    text = _as_path_string(local_path)
    if "://" in text:
        raise ValueError(f"拒绝远端 URL，SD3.5 权重必须是本地目录: {text!r}")
    path = Path(text).expanduser()
    if not path.exists():
        if not path.is_absolute() and len(path.parts) == 2:
            raise ValueError(
                f"拒绝远端 repo id 或不存在路径: {text!r}；SD3.5 权重必须是本地目录"
            )
        raise ValueError(f"本地权重路径不存在: {text!r}")
    if not path.is_dir():
        raise ValueError(f"本地权重路径不是目录: {text!r}")
    return path


def _scheduler_config_candidates(path: Path) -> list[Path]:
    return [path / "scheduler" / "scheduler_config.json", path / "scheduler_config.json"]


def _find_scheduler_config(path: Path) -> Path:
    for candidate in _scheduler_config_candidates(path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "找不到本地 scheduler config：期望 "
        + " 或 ".join(str(c) for c in _scheduler_config_candidates(path))
    )


def read_scheduler_config(local_path) -> dict[str, Any]:
    """Read the local scheduler_config.json; never fall back to built-in defaults."""
    path = validate_local_path(local_path)
    scheduler_path = _find_scheduler_config(path)
    text = scheduler_path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"scheduler config 不是 JSON object: {scheduler_path}")
    return data


def read_shift_fields(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return shift-related fields found in a local scheduler config.

    The field name is config-dependent (shift / base_shift / max_shift); read
    whatever exists rather than inventing a default.  Missing -> ValueError.
    """
    fields = {}
    for key in ("shift", "base_shift", "max_shift"):
        if key in config:
            fields[key] = config[key]
    if not fields:
        raise ValueError(
            "本地 scheduler config 未包含 shift / base_shift / max_shift 字段；"
            "禁止硬编码默认值，请确认真实 scheduler config"
        )
    return fields


def build_plan(local_path=None) -> dict[str, Any]:
    """Build an SD3.5 dry-run plan without importing torch/diffusers.

    If no path is supplied, read DIFFUSION_SD35_WEIGHTS.  Without it, return
    an unconfirmed placeholder with a copy-ready candidate text.
    """
    candidate = "DIFFUSION_SD35_WEIGHTS=/path/to/stable-diffusion-3.5-large"
    raw = local_path
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = os.environ.get("DIFFUSION_SD35_WEIGHTS")
    if not raw:
        return {
            "status": "unconfirmed",
            "local_path": None,
            "candidate": candidate,
            "note": "SD3.5 权重路径未确认：请提供本地目录，或设置 DIFFUSION_SD35_WEIGHTS",
        }
    path = validate_local_path(raw)
    scheduler_path = _find_scheduler_config(path)
    config = read_scheduler_config(path)
    return {
        "status": "ready",
        "local_path": str(path),
        "scheduler_config_path": str(scheduler_path),
        "scheduler_config": config,
        "shift_fields": read_shift_fields(config),
    }


def build_pipeline(local_path, *, device=None, dtype=None, **kwargs):
    """Build a SD3.5 diffusers pipeline from a LOCAL directory only.

    Order: validate_local_path -> read local scheduler config -> import torch.
    If torch/diffusers are absent this raises ImportError (optional extras).
    """
    path = validate_local_path(local_path)
    config = read_scheduler_config(path)
    read_shift_fields(config)

    import torch  # lazy: only after the local-path guard has passed
    from diffusers import StableDiffusion3Pipeline

    load_kwargs = dict(kwargs)
    load_kwargs.setdefault("local_files_only", True)
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    pipe = StableDiffusion3Pipeline.from_pretrained(str(path), **load_kwargs)
    if device is not None:
        pipe = pipe.to(device)
    return pipe

