#!/usr/bin/env python3
"""Run all diffusion-lab checks and print PASS/FAIL for each (exit 0/1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMMANDS = [
    ("unittest", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
    ("compileall", [sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts", "memory/tools"]),
    ("memory_lint", [sys.executable, str(ROOT / "memory" / "tools" / "memory_lint.py")]),
    ("skills_check", ["bash", str(ROOT / "skills" / "install_project_skills.sh"), "--check"]),
]


def _run_one(name: str, command: list[str]) -> bool:
    try:
        done = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
    except Exception as exc:  # noqa: BLE001
        print("[" + name + "] FAIL: " + repr(exc))
        return False
    status = "PASS" if done.returncode == 0 else "FAIL"
    print("[" + name + "] " + status + " (exit " + str(done.returncode) + ")")
    output = (done.stdout or "") + (done.stderr or "")
    lines = output.splitlines()
    for line in lines[-20:]:
        print("    " + line)
    return done.returncode == 0


def main() -> int:
    results = []
    for name, command in COMMANDS:
        results.append(_run_one(name, command))
    print("SUMMARY:", "PASS" if all(results) else "FAIL", str(sum(results)) + "/" + str(len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

