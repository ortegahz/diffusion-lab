#!/usr/bin/env python3
"""Print a diffusion-lab run plan. It never trains and never infers."""

from __future__ import annotations

import argparse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="diffusion-lab plan (print only; no training, no inference)"
    )
    parser.add_argument("--stage", choices=["all", "ddpm", "ddim", "flow", "sd35"], default="all")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    print("diffusion-lab plan (print only; no training, no inference)")
    print("stage:", args.stage)
    print("1) python scripts/check_env.py")
    print("2) ~/anaconda3/bin/python -m unittest discover -s tests -v")
    print("3) ~/anaconda3/bin/python -m compileall -q src tests scripts memory/tools")
    print("4) ~/anaconda3/bin/python scripts/verify_project.py")
    print("5) ~/anaconda3/bin/python scripts/sample_sd35.py --dry-run --local-path <本地权重目录>")
    print("未确认事项：服务器 / GPU 板卡 / 数据集路径 / SD3.5 权重路径 -> memory/memory.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

