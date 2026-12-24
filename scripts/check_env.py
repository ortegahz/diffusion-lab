#!/usr/bin/env python3
"""Print Python/numpy/torch/diffusers availability plus thread env vars.

Pure stdlib: uses importlib.util.find_spec (does not import the packages).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import sys


def _available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def main() -> int:
    print("python:", sys.version.split()[0], "(" + sys.executable + ")")
    print("platform:", platform.platform())
    for name in ("numpy", "torch", "diffusers"):
        print(name + ":", "available" if _available(name) else "missing")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        print(name + "=", os.environ.get(name, "<unset>"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

