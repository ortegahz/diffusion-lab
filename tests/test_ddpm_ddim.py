"""Numpy math tests for ddpm.py and ddim.py (skip when numpy is unavailable)."""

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
except ImportError:  # pragma: no cover - stdlib-only interpreter
    np = None
    HAS_NUMPY = False

if HAS_NUMPY:
    from diffusion_lab import ddpm, ddim, schedules


def _make_arrays(n=1000):
    betas = np.asarray(schedules.linear_beta_schedule(n), dtype=np.float64)
    abar = np.asarray(schedules.alphas_cumprod(betas), dtype=np.float64)
    return betas, abar


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestDDPM(unittest.TestCase):
    def setUp(self):
        self.betas, self.abar = _make_arrays()
        self.rng = np.random.default_rng(1234)

    def test_q_sample_matches_formula(self):
        x0 = self.rng.standard_normal((4, 5))
        eps = self.rng.standard_normal((4, 5))
        t = 100
        x = ddpm.q_sample(x0, eps, float(self.abar[t]))
        expected = np.sqrt(self.abar[t]) * x0 + np.sqrt(1.0 - self.abar[t]) * eps
        np.testing.assert_allclose(x, expected, rtol=1e-7, atol=1e-7)

    def test_predict_x0_from_eps_roundtrip(self):
        x0 = self.rng.standard_normal((3, 4))
        eps = self.rng.standard_normal((3, 4))
        t = 250
        x = ddpm.q_sample(x0, eps, float(self.abar[t]))
        x0_hat = ddpm.predict_x0_from_eps(x, eps, float(self.abar[t]))
        np.testing.assert_allclose(x0_hat, x0, rtol=1e-7, atol=1e-7)

    def test_q_sample_empirical_mean_and_variance(self):
        n = 100000
        t = 200
        eps = self.rng.standard_normal(n)
        xs = ddpm.q_sample(np.zeros(n), eps, float(self.abar[t]))
        expected_var = 1.0 - float(self.abar[t])
        self.assertLess(abs(float(xs.mean())), 0.02)
        self.assertAlmostEqual(float(xs.var()), expected_var, delta=0.05 * expected_var)

    def test_ddpm_posterior_matches_closed_form(self):
        x_t = self.rng.standard_normal((3, 3))
        x0 = self.rng.standard_normal((3, 3))
        t = 400
        beta_t = float(self.betas[t])
        ab_t = float(self.abar[t])
        ab_prev = float(self.abar[t - 1])
        expected_mean = (
            np.sqrt(1.0 - beta_t) * (1.0 - ab_prev) / (1.0 - ab_t) * x_t
            + np.sqrt(ab_prev) * beta_t / (1.0 - ab_t) * x0
        )
        expected_var = (1.0 - ab_prev) / (1.0 - ab_t) * beta_t
        mean, var = ddpm.ddpm_posterior(x_t, x0, t, self.betas, self.abar)
        np.testing.assert_allclose(mean, expected_mean, rtol=1e-7, atol=1e-7)
        self.assertAlmostEqual(float(var), float(expected_var), places=10)

    def test_ddpm_step_t0_returns_x0_hat(self):
        x_t = self.rng.standard_normal(5)
        eps = self.rng.standard_normal(5)
        out = ddpm.ddpm_step(x_t, 0, eps, self.betas, self.abar)
        expected = ddpm.predict_x0_from_eps(x_t, eps, float(self.abar[0]))
        np.testing.assert_allclose(out, expected, rtol=1e-7, atol=1e-7)

    def test_p_sample_loop_smoke(self):
        out = ddpm.p_sample_loop(
            (2, 3), lambda x, t: np.zeros_like(x) * 0.0, self.betas, self.abar, seed=3
        )
        self.assertEqual(out.shape, (2, 3))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_simple_loss(self):
        eps = np.array([1.0, 2.0, 3.0])
        pred = np.array([1.0, 1.0, 1.0])
        self.assertAlmostEqual(float(ddpm.simple_loss(eps, pred)), (0 + 1 + 4) / 3)


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestDDIM(unittest.TestCase):
    def setUp(self):
        self.betas, self.abar = _make_arrays(50)
        self.rng = np.random.default_rng(4321)
        self.timesteps = list(range(49, -1, -1))

    def test_ddim_eta0_deterministic(self):
        eps_fn = lambda x, t: np.full_like(x, 0.01) + 0.001 * x
        a = ddim.ddim_sample(eps_fn, (2, 3), self.timesteps, self.abar, eta=0.0, seed=7)
        b = ddim.ddim_sample(eps_fn, (2, 3), self.timesteps, self.abar, eta=0.0, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_ddim_oracle_eps_last_step_reconstructs_x0(self):
        t = 10
        x0 = self.rng.standard_normal((3, 3))
        eps = self.rng.standard_normal((3, 3))
        x_t = ddpm.q_sample(x0, eps, float(self.abar[t]))
        out = ddim.ddim_step(x_t, t, -1, eps, self.abar, eta=0.0)
        self.assertLess(float(np.max(np.abs(out - x0))), 1e-5)

    def test_ddim_oracle_eps_via_ddim_sample(self):
        t = 20
        x0 = self.rng.standard_normal((2, 2))
        eps = self.rng.standard_normal((2, 2))
        x_t = ddpm.q_sample(x0, eps, float(self.abar[t]))
        out = ddim.ddim_sample(
            lambda x, tt: eps, (2, 2), [t], self.abar, eta=0.0, seed=0, initial_noise=x_t
        )
        self.assertLess(float(np.max(np.abs(out - x0))), 1e-5)

    def test_ddim_eta_positive_differs_by_seed(self):
        eps_fn = lambda x, t: np.full_like(x, 0.01)
        a = ddim.ddim_sample(eps_fn, (2, 3), self.timesteps, self.abar, eta=0.5, seed=1)
        b = ddim.ddim_sample(eps_fn, (2, 3), self.timesteps, self.abar, eta=0.5, seed=2)
        self.assertFalse(np.allclose(a, b))

    def test_ddim_subsequence_timesteps(self):
        ts = [49, 30, 10, 0]
        out = ddim.ddim_sample(lambda x, t: np.zeros_like(x), (2, 2), ts, self.abar, eta=0.0, seed=0)
        self.assertEqual(out.shape, (2, 2))
        with self.assertRaises(ValueError):
            ddim.ddim_sample(lambda x, t: np.zeros_like(x), (2, 2), [0, 1], self.abar)

    def test_ddim_invalid_eta_raises(self):
        x = np.zeros(2)
        with self.assertRaises(ValueError):
            ddim.ddim_step(x, 1, 0, np.zeros(2), self.abar, eta=1.5)


if __name__ == "__main__":
    unittest.main()

