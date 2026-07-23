from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load_audit():
    path = ROOT / "scripts/45_pooling_semantics_audit.py"
    spec = importlib.util.spec_from_file_location("pooling_semantics_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit()


class PoolingSemanticsAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(13)
        raw = rng.gamma(shape=1.3, scale=1.0, size=(80, 6, 6))
        self.views = raw / raw.sum(axis=2, keepdims=True)
        self.labels = np.argmax(self.views[:, 2, :], axis=1)

    def test_pool_outputs_are_distributions(self) -> None:
        weights = np.asarray([0.05, 0.10, 0.25, 0.15, 0.20, 0.25])
        for operator in ("linear", "log"):
            pooled = AUDIT._pool(self.views, weights, operator)
            self.assertTrue(np.all(pooled >= 0.0))
            np.testing.assert_allclose(pooled.sum(axis=1), 1.0, atol=1e-10)

    def test_learned_weights_respect_simplex_and_improve_training_nll(self) -> None:
        uniform = np.full(self.views.shape[1], 1.0 / self.views.shape[1])
        row_idx = np.arange(len(self.labels))
        for operator in ("linear", "log"):
            learned = AUDIT._fit_weights(self.views, self.labels, operator)
            self.assertTrue(np.all(learned >= -1e-12))
            self.assertTrue(np.all(learned <= 1.0 + 1e-12))
            self.assertAlmostEqual(float(learned.sum()), 1.0, places=10)
            uniform_pool = AUDIT._pool(self.views, uniform, operator)
            learned_pool = AUDIT._pool(self.views, learned, operator)
            uniform_nll = -np.log(
                uniform_pool[row_idx, self.labels].clip(AUDIT.EPS, 1.0)
            ).mean()
            learned_nll = -np.log(
                learned_pool[row_idx, self.labels].clip(AUDIT.EPS, 1.0)
            ).mean()
            self.assertLessEqual(float(learned_nll), float(uniform_nll) + 1e-9)

    def test_restricted_weight_set_interpolates_point_and_full_hull(self) -> None:
        weights = np.asarray([0.05, 0.10, 0.25, 0.15, 0.20, 0.25])
        singleton = AUDIT._restricted_hull_vector(self.views, weights, 0.0)
        full = AUDIT._restricted_hull_vector(self.views, weights, 1.0)
        pooled = AUDIT._linear_pool(self.views, weights)
        np.testing.assert_allclose(singleton[:, :6], pooled, atol=1e-12)
        np.testing.assert_allclose(singleton[:, 6:12], pooled, atol=1e-12)
        np.testing.assert_allclose(singleton[:, 12], 0.0, atol=1e-12)
        np.testing.assert_allclose(full[:, :6], self.views.min(axis=1), atol=1e-12)
        np.testing.assert_allclose(full[:, 6:12], self.views.max(axis=1), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
