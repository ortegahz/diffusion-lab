"""Pure-stdlib unit tests for diffusion_lab.schedules (no numpy needed)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from diffusion_lab import __version__
from diffusion_lab import schedules as S


class TestSchedules(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "0.1.0")

    def test_linear_beta_schedule_shape(self):
        betas = S.linear_beta_schedule(1000)
        self.assertEqual(len(betas), 1000)
        self.assertAlmostEqual(betas[0], 1e-4)
        self.assertAlmostEqual(betas[-1], 0.02)
        self.assertTrue(all(0.0 < b < 1.0 for b in betas))

    def test_linear_beta_schedule_is_linear(self):
        betas = S.linear_beta_schedule(11)
        diffs = [betas[i + 1] - betas[i] for i in range(10)]
        for d in diffs:
            self.assertAlmostEqual(d, diffs[0], places=12)

    def test_cosine_beta_schedule_shape(self):
        betas = S.cosine_beta_schedule(1000)
        self.assertEqual(len(betas), 1000)
        self.assertTrue(all(0.0 <= b <= 0.999 for b in betas))
        self.assertGreater(betas[-1], betas[0])

    def test_alphas_cumprod_monotonic_and_range(self):
        for betas in (
            S.linear_beta_schedule(1000),
            S.cosine_beta_schedule(1000),
        ):
            abar = S.alphas_cumprod(betas)
            self.assertEqual(len(abar), len(betas))
            self.assertAlmostEqual(abar[0], 1.0, places=3)
            self.assertTrue(all(0.0 < value <= 1.0 for value in abar))
            for i in range(1, len(abar)):
                self.assertLess(abar[i], abar[i - 1])

    def test_alphas_cumprod_matches_manual_product(self):
        betas = [0.1, 0.2, 0.3]
        self.assertEqual(S.alphas_cumprod(betas), [0.9, 0.9 * 0.8, 0.9 * 0.8 * 0.7])

    def test_time_shift_identity_and_endpoints(self):
        for sigma in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.assertAlmostEqual(S.time_shift(1.0, sigma), sigma, places=12)
            self.assertEqual(S.time_shift(2.5, 0.0), 0.0)
            self.assertEqual(S.time_shift(2.5, 1.0), 1.0)

    def test_time_shift_monotonic(self):
        sigmas = [i / 20.0 for i in range(21)]
        shifted = [S.time_shift(2.5, s) for s in sigmas]
        for i in range(1, len(shifted)):
            self.assertGreater(shifted[i], shifted[i - 1])
        by_shift = [S.time_shift(s, 0.3) for s in (0.5, 1.0, 2.0, 4.0)]
        for i in range(1, len(by_shift)):
            self.assertGreater(by_shift[i], by_shift[i - 1])

    def test_t_sigma_roundtrip(self):
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.assertAlmostEqual(S.sigma_to_t(S.t_to_sigma(t)), t, places=12)
            self.assertAlmostEqual(S.t_to_sigma(t), 1.0 - t, places=12)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            S.linear_beta_schedule(0)
        with self.assertRaises(ValueError):
            S.linear_beta_schedule(10, beta_start=-0.1)
        with self.assertRaises(ValueError):
            S.linear_beta_schedule(10, beta_start=0.5, beta_end=0.2)
        with self.assertRaises(ValueError):
            S.alphas_cumprod([-0.1])
        with self.assertRaises(ValueError):
            S.time_shift(0.0, 0.5)
        with self.assertRaises(ValueError):
            S.time_shift(1.0, 1.5)
        with self.assertRaises(ValueError):
            S.t_to_sigma(-0.1)

    def test_package_import_is_light(self):
        code = (
            "import sys; sys.path.insert(0, " + repr(str(SRC)) + "); "
            "import diffusion_lab; "
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules; "
            "print(diffusion_lab.__version__)"
        )
        done = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("0.1.0", done.stdout)

    def test_schedules_import_is_stdlib_only(self):
        code = (
            "import sys; sys.path.insert(0, " + repr(str(SRC)) + "); "
            "import diffusion_lab.schedules; "
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules"
        )
        done = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()

