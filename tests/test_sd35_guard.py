"""Pure-stdlib guard tests for diffusion_lab.sd35 (no torch needed)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from diffusion_lab import sd35


class _ForbiddenTorchFinder:
    def __init__(self):
        self.seen = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "diffusers"):
            self.seen.append(fullname)
            raise AssertionError("guard 失效：尝试 import " + fullname)
        return None


class TestSD35Guard(unittest.TestCase):
    def test_import_sd35_does_not_import_torch(self):
        code = (
            "import sys; sys.path.insert(0, " + repr(str(SRC)) + "); "
            "import diffusion_lab.sd35; "
            "assert 'torch' not in sys.modules and 'diffusers' not in sys.modules"
        )
        done = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_validate_accepts_local_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = sd35.validate_local_path(tmp)
            self.assertEqual(Path(result), Path(tmp))

    def test_validate_rejects_remote_repo_id(self):
        with self.assertRaises(ValueError):
            sd35.validate_local_path("stabilityai/stable-diffusion-3.5-large")

    def test_validate_rejects_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "does-not-exist")
            with self.assertRaises(ValueError):
                sd35.validate_local_path(missing)

    def test_validate_rejects_file(self):
        with tempfile.NamedTemporaryFile() as handle:
            with self.assertRaises(ValueError):
                sd35.validate_local_path(handle.name)

    def test_guard_happens_before_any_torch_import_attempt(self):
        finder = _ForbiddenTorchFinder()
        sys.meta_path.insert(0, finder)
        try:
            with self.assertRaises(ValueError):
                sd35.build_pipeline("stabilityai/stable-diffusion-3.5-large")
            with self.assertRaises(ValueError):
                sd35.build_pipeline("/definitely/not/a/real/diffusion-lab-weights-dir")
        finally:
            sys.meta_path.remove(finder)
        self.assertEqual(finder.seen, [])

    def test_read_scheduler_config_from_local_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            scheduler_dir = Path(tmp) / "scheduler"
            scheduler_dir.mkdir()
            (scheduler_dir / "scheduler_config.json").write_text(
                json.dumps({"shift": 2.75, "num_train_timesteps": 1000}), encoding="utf-8"
            )
            config = sd35.read_scheduler_config(tmp)
            self.assertEqual(config["shift"], 2.75)

    def test_build_plan_reads_shift_from_local_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            scheduler_dir = Path(tmp) / "scheduler"
            scheduler_dir.mkdir()
            (scheduler_dir / "scheduler_config.json").write_text(
                json.dumps({"shift": 1.25}), encoding="utf-8"
            )
            plan = sd35.build_plan(tmp)
            self.assertEqual(plan["status"], "ready")
            self.assertEqual(plan["shift_fields"]["shift"], 1.25)
            self.assertIn("scheduler_config", plan)

    def test_build_plan_unconfirmed_when_path_missing(self):
        old = os.environ.pop("DIFFUSION_SD35_WEIGHTS", None)
        try:
            plan = sd35.build_plan(None)
        finally:
            if old is not None:
                os.environ["DIFFUSION_SD35_WEIGHTS"] = old
        self.assertEqual(plan["status"], "unconfirmed")
        self.assertIn("DIFFUSION_SD35_WEIGHTS", json.dumps(plan, ensure_ascii=False))

    def test_missing_scheduler_config_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                sd35.read_scheduler_config(tmp)

    def test_missing_shift_fields_is_error(self):
        with self.assertRaises(ValueError):
            sd35.read_shift_fields({"num_train_timesteps": 1000})


if __name__ == "__main__":
    unittest.main()

