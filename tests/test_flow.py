"""Numpy math tests for flow.py (skip when numpy is unavailable)."""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    HAS_NUMPY = False

if HAS_NUMPY:
    from diffusion_lab import flow, schedules


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestFlow(unittest.TestCase):
    def test_interpolate_endpoints_and_midpoint(self):
        x0 = np.array([1.0, 2.0, 3.0])
        x1 = np.array([5.0, 2.0, -1.0])
        np.testing.assert_allclose(flow.rectified_flow_interpolate(x0, x1, 0.0), x0)
        np.testing.assert_allclose(flow.rectified_flow_interpolate(x0, x1, 1.0), x1)
        np.testing.assert_allclose(flow.rectified_flow_interpolate(x0, x1, 0.5), (x0 + x1) / 2)

    def test_velocity_target(self):
        x0 = np.array([1.0, 2.0])
        x1 = np.array([3.0, 4.0])
        np.testing.assert_allclose(flow.velocity_target(x0, x1), np.array([2.0, 2.0]))

    def test_oracle_velocity_euler_recovers_x0(self):
        x0 = np.array([0.5, -1.5, 2.0])
        x1 = np.array([1.0, 0.0, -2.0])
        x_t = flow.rectified_flow_interpolate(x0, x1, 1.0)
        v = flow.velocity_target(x0, x1)
        out = flow.euler_step(x_t, v, dt=-1)
        np.testing.assert_allclose(out, x0, rtol=0, atol=1e-12)

    def test_shifted_sigma_sequence_endpoints_and_monotonic(self):
        seq = flow.shifted_sigma_sequence(10, 2.5)
        self.assertEqual(len(seq), 11)
        self.assertEqual(float(seq[0]), 1.0)
        self.assertEqual(float(seq[-1]), 0.0)
        for i in range(1, len(seq)):
            self.assertGreater(seq[i - 1], seq[i])
        for i in range(len(seq)):
            self.assertAlmostEqual(float(seq[i]), schedules.time_shift(2.5, 1.0 - i / 10.0))

    def test_shift_sigma_matches_time_shift(self):
        self.assertAlmostEqual(flow.shift_sigma(0.3, 2.5), schedules.time_shift(2.5, 0.3))
        self.assertAlmostEqual(flow.shift_sigma(0.3, 1.0), 0.3)

    def test_invalid_shift_sequence(self):
        with self.assertRaises(ValueError):
            flow.shifted_sigma_sequence(0, 1.0)
        with self.assertRaises(ValueError):
            flow.shift_sigma(0.5, 0.0)


if __name__ == "__main__":
    unittest.main()

