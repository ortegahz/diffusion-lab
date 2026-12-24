"""Rectified-flow math in numpy (no torch).

Formula correspondence: docs/01-采样器数学口径.md section 3.
"""

from __future__ import annotations

import numpy as np

from .schedules import time_shift

__all__ = [
    "rectified_flow_interpolate",
    "velocity_target",
    "euler_step",
    "shift_sigma",
    "shifted_sigma_sequence",
    "shifted_sigma_schedule",
]


def rectified_flow_interpolate(x0, x1, t):
    """Line interpolation: x_t = (1 - t) * x0 + t * x1 (t=0 clean, t=1 noise)."""
    t_arr = np.asarray(t, dtype=np.float64)
    return (1.0 - t_arr) * np.asarray(x0, dtype=np.float64) + t_arr * np.asarray(x1, dtype=np.float64)


def velocity_target(x0, x1):
    """The rectified-flow target: v = x1 - x0."""
    return np.asarray(x1, dtype=np.float64) - np.asarray(x0, dtype=np.float64)


def euler_step(x, v, dt):
    """Euler update: x_next = x + dt * v (to go t=1 -> t=0 use dt=-1)."""
    return np.asarray(x, dtype=np.float64) + float(dt) * np.asarray(v, dtype=np.float64)


def shift_sigma(sigma, shift):
    """Apply the sigma shift formula: shift(s, sigma) = s*sigma/(1+(s-1)*sigma)."""
    return time_shift(shift, sigma)


def shifted_sigma_sequence(num_steps: int, shift: float = 1.0):
    """Base sigma grid (1 -> 0) passed through shift(s, .); length num_steps + 1."""
    n = int(num_steps)
    if n < 1:
        raise ValueError("num_steps 必须 >= 1")
    base = np.linspace(1.0, 0.0, n + 1)
    out = np.array([shift_sigma(float(sigma), shift) for sigma in base], dtype=np.float64)
    out[0] = 1.0
    out[-1] = 0.0
    return out


def shifted_sigma_schedule(num_steps: int, shift: float = 1.0):
    """Alias of shifted_sigma_sequence (kept for docs wording compatibility)."""
    return shifted_sigma_sequence(num_steps, shift)

