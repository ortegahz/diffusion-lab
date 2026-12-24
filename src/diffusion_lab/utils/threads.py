"""Thread-count helpers (stdlib only, OMP/MKL/OPENBLAS capped at 4)."""

from __future__ import annotations

import os

__all__ = ["THREAD_ENV_VARS", "MAX_THREADS", "enforce_thread_limits", "thread_env"]

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
MAX_THREADS = 4


def enforce_thread_limits(limit: int = MAX_THREADS, env=None) -> dict[str, str]:
    """Cap OMP/MKL/OPENBLAS thread env vars at <= 4 (default 4).

    Existing lower values are kept; unset or higher values become limit.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > MAX_THREADS:
        raise ValueError(f"limit 必须是 1..{MAX_THREADS} 的整数，收到 {limit!r}")
    target = os.environ if env is None else env
    applied: dict[str, str] = {}
    for name in THREAD_ENV_VARS:
        current = target.get(name)
        try:
            current_int = int(current) if current is not None else None
        except (TypeError, ValueError):
            current_int = None
        if current is None or current_int is None or current_int > limit:
            target[name] = str(limit)
        applied[name] = str(target[name])
    return applied


def thread_env(env=None) -> dict[str, str]:
    """Return the current thread-related env values (or '<unset>')."""
    target = os.environ if env is None else env
    return {name: target.get(name, "<unset>") for name in THREAD_ENV_VARS}

