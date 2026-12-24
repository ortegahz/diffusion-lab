"""DDIM sampler math in numpy (no torch).

Formula correspondence: docs/01-采样器数学口径.md section 2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

__all__ = ["ddim_step", "ddim_sample"]


def _alpha_bar_at(alphas_cumprod, index: int) -> float:
    if index < 0:
        return 1.0
    arr = np.asarray(alphas_cumprod, dtype=np.float64)
    if index >= arr.shape[0]:
        raise IndexError(f"timestep {index} 超出 alphas_cumprod 长度 {arr.shape[0]}")
    value = float(arr[index])
    if not np.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"alphas_cumprod[{index}] 不在 (0, 1] 内: {value!r}")
    return value


def ddim_step(x_t, t, t_prev, eps, alphas_cumprod, eta=0.0, noise=None):
    """One DDIM step from t to t_prev (t_prev=-1 means alpha_bar_prev = 1).

    x0_hat = (x_t - sqrt(1 - a_bar_t) * eps) / sqrt(a_bar_t)
    sigma_t = eta * sqrt((1 - a_bar_prev)/(1 - a_bar_t)) * sqrt(1 - a_bar_t/a_bar_prev)
    x_{prev} = sqrt(a_bar_prev) * x0_hat + sqrt(1 - a_bar_prev - sigma_t^2) * eps + sigma_t * z
    """
    eta_value = float(eta)
    if not np.isfinite(eta_value) or eta_value < 0.0 or eta_value > 1.0:
        raise ValueError(f"eta 必须在 [0, 1] 内，收到 {eta!r}")

    a_bar_t = _alpha_bar_at(alphas_cumprod, int(t))
    a_bar_prev = _alpha_bar_at(alphas_cumprod, -1 if t_prev is None else int(t_prev))

    x_t_arr = np.asarray(x_t, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    x0_hat = (x_t_arr - np.sqrt(1.0 - a_bar_t) * eps_arr) / np.sqrt(a_bar_t)

    if a_bar_prev == 1.0:
        sigma_sq = 0.0
    else:
        sigma_sq = eta_value ** 2 * ((1.0 - a_bar_prev) / (1.0 - a_bar_t)) * (
            1.0 - a_bar_t / a_bar_prev
        )
    sigma = float(np.sqrt(max(sigma_sq, 0.0)))
    inner = 1.0 - a_bar_prev - sigma_sq
    if inner < 0.0 and inner > -1e-12:
        inner = 0.0

    out = np.sqrt(a_bar_prev) * x0_hat + np.sqrt(max(inner, 0.0)) * eps_arr
    if sigma > 0.0:
        if noise is None:
            noise = np.random.standard_normal(np.shape(x_t_arr))
        out = out + sigma * np.asarray(noise, dtype=np.float64)
    return out


def ddim_sample(
    eps_fn: Callable,
    shape,
    timesteps: Sequence[int],
    alphas_cumprod,
    eta: float = 0.0,
    seed: int = 0,
    initial_noise=None,
):
    """Run a DDIM sampler over an arbitrary descending subsequence of timesteps.

    eps_fn(x, t) must return the predicted epsilon for the current x_t and t.
    With eta == 0 the sampler is deterministic (same seed -> identical output).
    """
    ts = [int(v) for v in timesteps]
    if not ts:
        raise ValueError("timesteps 不能为空")
    for i in range(len(ts) - 1):
        if ts[i] <= ts[i + 1]:
            raise ValueError("timesteps 必须严格递减")
    n = len(np.asarray(alphas_cumprod))
    if any(v < 0 or v >= n for v in ts):
        raise ValueError("timesteps 含有越界索引")

    rng = np.random.default_rng(seed)
    if initial_noise is None:
        x = rng.standard_normal(tuple(shape))
    else:
        x = np.asarray(initial_noise, dtype=np.float64).copy()

    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        eps_hat = eps_fn(x, t)
        noise = rng.standard_normal(np.shape(x)) if eta > 0 else None
        x = ddim_step(x, t, t_prev, eps_hat, alphas_cumprod, eta=eta, noise=noise)
    return x

