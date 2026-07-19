from __future__ import annotations

import unittest

import numpy as np

from oesc_rag.controller.credal_controller import (
    credal_diagnostics,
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
