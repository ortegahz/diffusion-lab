"""Seeding helpers: stdlib random always, numpy seeding only if installed."""

from __future__ import annotations

import random

__all__ = ["seed_everything", "get_rng", "make_numpy_rng"]


def seed_everything(seed: int) -> None:
    """Seed stdlib random and (if numpy is available) numpy's legacy RNG."""
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def get_rng(seed: int | None = None) -> random.Random:
    """Return an isolated stdlib random.Random instance."""
    return random.Random(seed)


def make_numpy_rng(seed: int):
    """Return a numpy Generator when numpy is installed; otherwise ImportError."""
    import numpy as np

    return np.random.default_rng(seed)

