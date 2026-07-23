"""Regression guards for benchmark-construction metadata leakage."""

from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class NoTimeLabelLeakageTest(unittest.TestCase):
    def test_offline_controller_scripts_infer_time_sensitivity_from_question(self) -> None:
        scripts = [
            "07_retune_thresholds.py",
            "09_reclassify.py",
            "10_ablation_no_ccrit.py",
            "13_heldout_split.py",
            "14_heldout_multiseed.py",
            "22_fair_retune_real.py",
            "24_tune_credal.py",
            "25_train_credal_memory.py",
            "31_credal_geometry_ablation.py",
            "33_validate_credal_answer_gate.py",
            "34_review_response_experiments.py",
            "36_fair_representation_and_collisions.py",
        ]
        forbidden = (
            "sample.time_sensitive",
            "s.time_sensitive",
            '.get("time_sensitive", False)',
        )
        for name in scripts:
            source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            with self.subTest(script=name):
                self.assertIn("is_time_sensitive", source)
                for token in forbidden:
                    self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
