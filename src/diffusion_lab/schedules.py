"""Scheduler math for diffusion models (pure stdlib, no numpy/torch).

Conventions used throughout this project (see docs/01):
    t in [0, 1]: t=0 is the clean sample, t=1 is pure noise.
    sigma = 1 - t: sigma=0 is clean, sigma=1 is pure noise.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence

__all__ = [
    "linear_beta_schedule",
    "cosine_beta_schedule",
    "alphas_cumprod",
    "time_shift",
    "t_to_sigma",
    "sigma_to_t",
]


def _require_positive_int(num_timesteps: int, name: str = "num_timesteps") -> int:
    if isinstance(num_timesteps, bool):
        raise ValueError(f"{name} 必须是正整数，收到 bool")
    try:
        value = operator.index(num_timesteps)
    except TypeError as exc:
        raise ValueError(f"{name} 必须是整数，收到 {type(num_timesteps).__name__}") from exc
    if value < 1:
        raise ValueError(f"{name} 必须 >= 1，收到 {value}")
    return value


def _require_probability(value: float, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是 [0, 1] 内的数，收到 {value!r}") from exc
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} 必须在 [0, 1] 内，收到 {value!r}")
    return out


def linear_beta_schedule(
    num_timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> list[float]:
    """Return a linear beta schedule (length num_timesteps, pure stdlib)."""
    n = _require_positive_int(num_timesteps)
    start = float(beta_start)
    end = float(beta_end)
    if not (0.0 <= start <= end < 1.0):
        raise ValueError(
            f"需要 0 <= beta_start <= beta_end < 1，收到 start={beta_start!r}, end={beta_end!r}"
        )
    if n == 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + step * i for i in range(n)]


def cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> list[float]:
    """Cosine beta schedule (cosine-squared alphas_cumprod, normalized).

    Implements: a_bar_t = cos^2(((t/T) + s) / (1 + s) * pi/2), normalized by
    a_bar_0, then beta_t = 1 - a_bar_t / a_bar_{t-1}, clipped to [0, 1].
    """
    n = _require_positive_int(num_timesteps)
    s_value = float(s)
    if not math.isfinite(s_value) or s_value <= 0.0:
        raise ValueError(f"s 必须是正有限数，收到 {s!r}")

    def _cos_sq(i: int) -> float:
        phase = ((i / n) + s_value) / (1.0 + s_value) * math.pi / 2.0
        return math.cos(phase) ** 2

    base = _cos_sq(0)
    a_bar = [_cos_sq(i) / base for i in range(n + 1)]
    betas = []
    for i in range(n):
        beta = 1.0 - a_bar[i + 1] / a_bar[i]
        if beta < 0.0:
            beta = 0.0
        elif beta > 0.999:
            beta = 0.999
        betas.append(beta)
    return betas


def alphas_cumprod(betas: Sequence[float] | Iterable[float]) -> list[float]:
    """Return a_bar_t = prod_{s<=t} (1 - beta_s), length len(betas)."""
    out: list[float] = []
    acc = 1.0
    for index, beta in enumerate(betas):
        value = float(beta)
        if not math.isfinite(value) or value < 0.0 or value >= 1.0:
            raise ValueError(f"betas[{index}] 必须在 [0, 1) 内，收到 {beta!r}")
        acc *= 1.0 - value
        out.append(acc)
    if not out:
        raise ValueError("betas 不能为空")
    return out


def time_shift(s: float, sigma: float) -> float:
    """Time-shift sigma: shift(s, sigma) = s*sigma / (1 + (s - 1)*sigma).

    Signature follows docs/01: time_shift(s, sigma). s > 0, sigma in [0, 1].
    """
    shift = float(s)
    sig = _require_probability(sigma, "sigma")
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(f"s 必须是正有限数，收到 {s!r}")
    denom = 1.0 + (shift - 1.0) * sig
    if denom <= 0.0:
        raise ValueError("time_shift 分母必须为正")
    return shift * sig / denom


def t_to_sigma(t: float) -> float:
    """Convert t (0=clean, 1=noise) to sigma = 1 - t."""
    return 1.0 - _require_probability(t, "t")


def sigma_to_t(sigma: float) -> float:
    """Convert sigma (0=clean, 1=noise) to t = 1 - sigma."""
    return 1.0 - _require_probability(sigma, "sigma")

