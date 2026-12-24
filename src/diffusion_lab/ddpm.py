"""DDPM math in numpy (no torch).

Formula correspondence: docs/01-采样器数学口径.md section 1.
Canonical q_sample signature per docs: q_sample(x0, eps, alphas_cumprod_t).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "q_sample",
    "predict_x0_from_eps",
    "ddpm_posterior",
    "ddpm_posterior_mean",
    "ddpm_posterior_variance",
    "ddpm_step",
    "p_sample",
    "p_sample_loop",
    "simple_loss",
]


def _alpha_bar_scalar(alphas_cumprod_t) -> float:
    arr = np.asarray(alphas_cumprod_t, dtype=np.float64)
    if arr.ndim != 0:
        raise ValueError("alphas_cumprod_t 必须是标量（先按 t 取出）")
    value = float(arr)
    if not np.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"alphas_cumprod_t 必须在 (0, 1] 内，收到 {value!r}")
    return value


def _resolve_alpha_bar(
    alphas_cumprod_t=None,
    t=None,
    alphas_cumprod=None,
) -> float:
    """Resolve an alpha-bar scalar from either a scalar or an indexed array."""
    if alphas_cumprod is not None:
        if t is None:
            raise ValueError("给了 alphas_cumprod 就必须给 t")
        arr = np.asarray(alphas_cumprod, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("alphas_cumprod 必须是一维序列")
        index = int(t)
        if index < 0 or index >= arr.shape[0]:
            raise IndexError(f"t={index} 超出 alphas_cumprod 范围 [0, {arr.shape[0]})")
        return _alpha_bar_scalar(arr[index])
    if alphas_cumprod_t is None:
        raise ValueError("缺少 alphas_cumprod_t")
    return _alpha_bar_scalar(alphas_cumprod_t)


def q_sample(x0, eps=None, alphas_cumprod_t=None, t=None, alphas_cumprod=None):
    """Forward DDPM sampling: x_t = sqrt(a_bar_t) * x0 + sqrt(1 - a_bar_t) * eps.

    Canonical call (docs/01): q_sample(x0, eps, alphas_cumprod_t).
    Also accepts q_sample(x0, eps=..., t=..., alphas_cumprod=...).
    """
    if eps is None:
        raise TypeError("q_sample 缺少 eps")
    # Common alternate positional form: q_sample(x0, t, eps, alphas_cumprod)
    if (
        isinstance(eps, (int, np.integer))
        and alphas_cumprod is None
        and alphas_cumprod_t is not None
        and np.ndim(alphas_cumprod_t) > 0
        and t is not None
        and np.ndim(t) > 0
    ):
        real_t = int(eps)
        real_eps = alphas_cumprod_t
        real_ab = t
        abar = _resolve_alpha_bar(t=real_t, alphas_cumprod=real_ab)
        eps = real_eps
    else:
        abar = _resolve_alpha_bar(alphas_cumprod_t, t, alphas_cumprod)
    x0_arr = np.asarray(x0, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    return np.sqrt(abar) * x0_arr + np.sqrt(1.0 - abar) * eps_arr


def predict_x0_from_eps(x_t, eps=None, alphas_cumprod_t=None, t=None, alphas_cumprod=None):
    """Predict x0 from epsilon: x0_hat = (x_t - sqrt(1 - a_bar_t)*eps) / sqrt(a_bar_t)."""
    if eps is None:
        raise TypeError("predict_x0_from_eps 缺少 eps")
    abar = _resolve_alpha_bar(alphas_cumprod_t, t, alphas_cumprod)
    x_t_arr = np.asarray(x_t, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    return (x_t_arr - np.sqrt(1.0 - abar) * eps_arr) / np.sqrt(abar)


def _posterior_parts(t, betas, alphas_cumprod):
    betas_arr = np.asarray(betas, dtype=np.float64)
    ab_arr = np.asarray(alphas_cumprod, dtype=np.float64)
    ti = int(t)
    if ti < 0 or ti >= betas_arr.shape[0] or ti >= ab_arr.shape[0]:
        raise IndexError(f"t={ti} 超出 betas/alphas_cumprod 范围")
    beta_t = float(betas_arr[ti])
    a_bar_t = float(ab_arr[ti])
    a_bar_prev = 1.0 if ti == 0 else float(ab_arr[ti - 1])
    if not (0.0 < a_bar_t < 1.0):
        raise ValueError(f"alphas_cumprod[{ti}] 必须在 (0, 1) 内才能计算后验: {a_bar_t!r}")
    return ti, beta_t, a_bar_t, a_bar_prev


def ddpm_posterior_mean(x_t, x0, t, betas, alphas_cumprod):
    """Posterior mean: sqrt(alpha_t)(1-a_bar_prev)/(1-a_bar_t) x_t + sqrt(a_bar_prev) beta_t/(1-a_bar_t) x0."""
    _, beta_t, a_bar_t, a_bar_prev = _posterior_parts(t, betas, alphas_cumprod)
    alpha_t = 1.0 - beta_t
    coef_x = np.sqrt(alpha_t) * (1.0 - a_bar_prev) / (1.0 - a_bar_t)
    coef_x0 = np.sqrt(a_bar_prev) * beta_t / (1.0 - a_bar_t)
    return coef_x * np.asarray(x_t, dtype=np.float64) + coef_x0 * np.asarray(x0, dtype=np.float64)


def ddpm_posterior_variance(t, betas, alphas_cumprod):
    """Posterior variance: (1 - a_bar_prev) / (1 - a_bar_t) * beta_t."""
    _, beta_t, a_bar_t, a_bar_prev = _posterior_parts(t, betas, alphas_cumprod)
    return float((1.0 - a_bar_prev) / (1.0 - a_bar_t) * beta_t)


def ddpm_posterior(x_t, x0, t, betas, alphas_cumprod):
    """Return (posterior mean, posterior variance) for q(x_{t-1} | x_t, x0)."""
    mean = ddpm_posterior_mean(x_t, x0, t, betas, alphas_cumprod)
    variance = ddpm_posterior_variance(t, betas, alphas_cumprod)
    return mean, variance


def ddpm_step(x_t, t, eps, betas, alphas_cumprod, noise=None):
    """One DDPM reverse step: eps -> x0_hat -> posterior -> sample.

    At t == 0 the last jump returns x0_hat directly (no noise).
    """
    abar = float(np.asarray(alphas_cumprod, dtype=np.float64)[int(t)])
    x0_hat = predict_x0_from_eps(x_t, eps, abar)
    if int(t) == 0:
        return x0_hat
    mean, var = ddpm_posterior(x_t, x0_hat, t, betas, alphas_cumprod)
    if noise is None:
        noise = np.random.standard_normal(np.shape(x_t))
    return mean + np.sqrt(var) * np.asarray(noise, dtype=np.float64)


def p_sample(x_t, t, eps, betas, alphas_cumprod, noise=None):
    """One-step p_sample interface (equivalent to ddpm_step)."""
    return ddpm_step(x_t, t, eps, betas, alphas_cumprod, noise=noise)


def p_sample_loop(shape, eps_fn: Callable, betas, alphas_cumprod, seed: int = 0, initial_noise=None):
    """Loop from t = T-1 to 0 calling eps_fn(x, t) -> eps_hat."""
    shape = tuple(shape)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape) if initial_noise is None else np.asarray(initial_noise, dtype=np.float64).copy()
    steps = len(np.asarray(alphas_cumprod))
    for ti in range(steps - 1, -1, -1):
        eps_hat = eps_fn(x, ti)
        if ti == 0:
            x = p_sample(x, ti, eps_hat, betas, alphas_cumprod, noise=None)
        else:
            x = p_sample(x, ti, eps_hat, betas, alphas_cumprod, noise=rng.standard_normal(shape))
    return x


def simple_loss(eps, eps_pred):
    """Simple DDPM loss: mean((eps - eps_pred) ** 2)."""
    eps_arr = np.asarray(eps, dtype=np.float64)
    pred_arr = np.asarray(eps_pred, dtype=np.float64)
    return np.mean((eps_arr - pred_arr) ** 2)

