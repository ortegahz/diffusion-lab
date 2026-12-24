#!/usr/bin/env python3
"""SD3.5 dry-run CLI.

Default is --dry-run: print the local weights path and scheduler config only.
No torch import, no inference. A missing local weights path is a non-zero error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SD3.5 local-path dry-run (default)")
    parser.add_argument(
        "--local-path",
        "--weights-dir",
        dest="local_path",
        default=None,
        help="本地 SD3.5 权重目录（默认回落环境变量 DIFFUSION_SD35_WEIGHTS）",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", default=True, help="只打印计划（默认）")
    group.add_argument("--run", action="store_true", help="未实现：需要用户当轮明确授权")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.run:
        print("--run 未实现：未经用户当轮明确授权，不得启动 SD3.5 推理", file=sys.stderr)
        return 2

    raw = args.local_path or os.environ.get("DIFFUSION_SD35_WEIGHTS")
    if not raw:
        print(
            "错误：未提供本地 SD3.5 权重路径。请用 --local-path 或环境变量 "
            "DIFFUSION_SD35_WEIGHTS（候选：DIFFUSION_SD35_WEIGHTS=/path/to/stable-diffusion-3.5-large）",
            file=sys.stderr,
        )
        return 2

    from diffusion_lab import sd35

    try:
        plan = sd35.build_plan(raw)
    except (ValueError, OSError) as exc:
        print("错误：" + str(exc), file=sys.stderr)
        return 2

    print("diffusion-lab SD3.5 dry-run (no torch import, no inference)")
    print("local_path:", plan.get("local_path"))
    print("scheduler_config_path:", plan.get("scheduler_config_path"))
    print("scheduler_config:")
    print(json.dumps(plan.get("scheduler_config", {}), ensure_ascii=False, indent=2, sort_keys=True))
    print("shift_fields:")
    print(json.dumps(plan.get("shift_fields", {}), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

