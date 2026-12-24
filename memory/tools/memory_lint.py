#!/usr/bin/env python3
"""diffusion-lab memory 体系结构检查器（纯 stdlib）。

用法:
    python3 memory/tools/memory_lint.py

检查:
  1. memory_compact.md 行数 ≤ 60（wc -l 口径：换行符个数）
  2. memory.md 至少有一条 `## YYYY-MM-DD` 日期条目
  3. rules.md 存在且非空
退出码: 0 = 全部 PASS / 1 = 任一 FAIL
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MEMORY_DIR = Path(__file__).resolve().parents[1]
COMPACT_PATH = MEMORY_DIR / "memory_compact.md"
MEMORY_PATH = MEMORY_DIR / "memory.md"
RULES_PATH = MEMORY_DIR / "rules.md"
MAX_COMPACT_LINES = 60
DATE_HEADING = re.compile(r"^##[ \t]+\d{4}-\d{2}-\d{2}\b", re.MULTILINE)


def _count_lines(path: Path) -> int:
    """wc -l 口径：换行符个数。"""
    return path.read_bytes().count(b"\n")


def main() -> int:
    failures = 0

    if COMPACT_PATH.is_file():
        lines = _count_lines(COMPACT_PATH)
        if lines <= MAX_COMPACT_LINES:
            print(f"PASS memory_compact.md: {lines} 行 <= {MAX_COMPACT_LINES}")
        else:
            print(f"FAIL memory_compact.md: {lines} 行 > {MAX_COMPACT_LINES}")
            failures += 1
    else:
        print(f"FAIL memory_compact.md: 缺失 ({COMPACT_PATH})")
        failures += 1

    if MEMORY_PATH.is_file():
        text = MEMORY_PATH.read_text(encoding="utf-8", errors="replace")
        match = DATE_HEADING.search(text)
        if match:
            print(f"PASS memory.md: 日期条目存在 ({match.group(0).strip()})")
        else:
            print("FAIL memory.md: 未找到 ## YYYY-MM-DD 日期条目")
            failures += 1
    else:
        print(f"FAIL memory.md: 缺失 ({MEMORY_PATH})")
        failures += 1

    if RULES_PATH.is_file():
        text = RULES_PATH.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            print(f"PASS rules.md: 非空 ({len(text.splitlines())} 行)")
        else:
            print("FAIL rules.md: 空文件")
            failures += 1
    else:
        print(f"FAIL rules.md: 缺失 ({RULES_PATH})")
        failures += 1

    print(f"{'PASS' if failures == 0 else 'FAIL'} memory_lint: {failures} 个失败")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

