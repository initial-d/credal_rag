from __future__ import annotations

import unittest

import numpy as np

from oesc_rag.controller.credal_controller import (
    MAX_CALIBRATOR_CONTRACTION_RATIO,
    bounded_contraction_ratio,
    credal_diagnostics,
    credal_vector,
    get_extreme_distributions,
)
from oesc_rag.types import STATE_LABELS, StateFeatures


def _features(**overrides: float) -> StateFeatures:
    values = {
        "need_coverage": 0.8,
        "answer_support": 0.8,
        "source_conflict": 0.1,
        "answer_disagreement": 0.1,
        "claim_disagreement": 0.1,
        "retrieval_novelty": 0.5,
        "intent_ambiguity": 0.1,
        "freshness": 0.9,
        "critical_need_recall": 0.8,
        "criterion_ambiguity": 0.1,
        "strict_sufficiency": 0.8,
    }
    values.update(overrides)
    return StateFeatures(**values)


class CredalControllerTests(unittest.TestCase):
    def test_calibrator_vector_bounds_near_zero_previous_diameter(self) -> None:
        previous = _features(
            need_coverage=1.0,
            answer_support=1.0,
            source_conflict=0.0,
            answer_disagreement=0.0,
            claim_disagreement=0.0,
            retrieval_novelty=0.0,
            freshness=1.0,
            intent_ambiguity=0.0,
            critical_need_recall=1.0,
        )
        current = _features(
            need_coverage=0.0,
            answer_support=0.0,
            source_conflict=1.0,
            answer_disagreement=1.0,
            claim_disagreement=1.0,
            retrieval_novelty=1.0,
            freshness=0.0,
            intent_ambiguity=1.0,
            critical_need_recall=0.0,
        )
        vector = credal_vector(current, previous_features=previous, time_sensitive=True)
        self.assertTrue(np.all(np.isfinite(np.asarray(vector, dtype=float))))
        self.assertLessEqual(vector[-3], MAX_CALIBRATOR_CONTRACTION_RATIO)
        self.assertEqual(bounded_contraction_ratio(float("inf")), MAX_CALIBRATOR_CONTRACTION_RATIO)

    def test_each_expert_is_a_state_distribution(self) -> None:
        for mode, expected_views in (("controller", 5), ("separated", 6)):
            distributions = get_extreme_distributions(
                _features(),
                time_sensitive=True,
                expert_mode=mode,
            )
            self.assertEqual(distributions.shape, (expected_views, len(STATE_LABELS)))
            self.assertTrue(np.all(distributions >= 0.0))
            np.testing.assert_allclose(distributions.sum(axis=1), 1.0)

    def test_unknown_expert_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown credal expert_mode"):
            get_extreme_distributions(_features(), expert_mode="unknown")

    def test_diagnostics_report_round_to_round_geometry(self) -> None:
        previous = _features(source_conflict=0.9, claim_disagreement=0.9)
        current = _features(source_conflict=0.05, claim_disagreement=0.05)
        diagnostics = credal_diagnostics(
            current,
            previous_features=previous,
            time_sensitive=True,
            expert_mode="separated",
        )

        self.assertIsNotNone(diagnostics.contraction_ratio)
        self.assertIsNotNone(diagnostics.center_shift)
        self.assertGreaterEqual(diagnostics.diameter, 0.0)
        self.assertLessEqual(diagnostics.diameter, 1.0)
        self.assertEqual(set(diagnostics.lower), set(STATE_LABELS))
        self.assertEqual(set(diagnostics.upper), set(STATE_LABELS))


if __name__ == "__main__":
    unittest.main()
