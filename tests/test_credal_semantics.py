from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "credal_semantics_stress",
    ROOT / "scripts/44_credal_semantics_stress_test.py",
)
assert SPEC is not None and SPEC.loader is not None
STRESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STRESS)


class CredalSemanticInvarianceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.views = np.asarray(
            [
                [0.70, 0.10, 0.05, 0.05, 0.05, 0.05],
                [0.30, 0.20, 0.20, 0.10, 0.10, 0.10],
                [0.20, 0.15, 0.15, 0.20, 0.20, 0.10],
            ],
            dtype=float,
        )

    def test_duplicate_and_interior_generators_preserve_credal_hull_features(self) -> None:
        base = STRESS._vector(self.views, "credal_hull")
        for regime in ("duplicate", "interior", "redundant"):
            changed = STRESS._variant(self.views, regime, seed=19)
            np.testing.assert_allclose(
                STRESS._vector(changed, "credal_hull"),
                base,
                atol=1e-12,
                rtol=0.0,
            )

    def test_point_center_is_not_duplicate_invariant(self) -> None:
        duplicated = np.vstack([self.views, self.views[0]])
        self.assertFalse(
            np.allclose(
                STRESS._vector(self.views, "point_mean"),
                STRESS._vector(duplicated, "point_mean"),
            )
        )

    def test_complete_set_retains_cardinality_change(self) -> None:
        canonical = STRESS._vector(self.views, "full_set")
        duplicated = STRESS._vector(
            np.vstack([self.views, self.views[0]]),
            "full_set",
        )
        self.assertFalse(np.array_equal(canonical, duplicated))

    def test_hull_vertex_set_discards_duplicate_and_interior_generators(self) -> None:
        base = STRESS._vector(self.views, "hull_vertices")
        for regime in ("duplicate", "interior", "redundant"):
            changed = STRESS._variant(self.views, regime, seed=19)
            np.testing.assert_allclose(
                STRESS._vector(changed, "hull_vertices"),
                base,
                atol=1e-10,
                rtol=0.0,
            )

    def test_hull_vertex_set_retains_all_extreme_posteriors(self) -> None:
        interior = 0.4 * self.views[0] + 0.6 * self.views[1]
        vertices = STRESS._hull_vertices(np.vstack([self.views, interior]))
        self.assertEqual(len(vertices), len(self.views))
        for view in self.views:
            self.assertTrue(
                any(np.allclose(view, vertex) for vertex in vertices)
            )

    def test_compact_hull_functionals_are_not_injective(self) -> None:
        center = np.full(6, 1.0 / 6.0)
        scale = 1.0 / 12.0
        direction_a = scale * np.asarray([1, 1, 1, -1, -1, -1], dtype=float)
        direction_b = scale * np.asarray([1, 1, -1, 1, -1, -1], dtype=float)
        hull_a = np.vstack([center + direction_a, center - direction_a])
        hull_b = np.vstack([center + direction_b, center - direction_b])

        np.testing.assert_allclose(
            STRESS._vector(hull_a, "credal_hull"),
            STRESS._vector(hull_b, "credal_hull"),
            atol=1e-12,
            rtol=0.0,
        )
        self.assertFalse(
            np.array_equal(
                STRESS._vector(hull_a, "hull_vertices"),
                STRESS._vector(hull_b, "hull_vertices"),
            )
        )
        loss = np.asarray([1, 1, 1, -1, -1, -1], dtype=float)
        range_a = np.sort(hull_a @ loss)
        range_b = np.sort(hull_b @ loss)
        np.testing.assert_allclose(range_a, [-0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(range_b, [-1.0 / 6.0, 1.0 / 6.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
