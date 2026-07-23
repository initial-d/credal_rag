"""Re-tune rule-classifier thresholds including critical-need recall.

Reads pipeline result files (raw JSON from 02_run_pipeline.py), extracts
the current evidence-state signature vectors, and runs a brute-force grid search over
threshold combinations to maximise 6-way ActionAcc.

Usage:
    python scripts/07_retune_thresholds.py \
        --results data/results/cross_model_d_rule.json \
        --benchmark data/benchmark/samples_full.json \
        --out data/results/cross_model_d_thresholds.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.rule_classifier import classify_state  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import StateFeatures  # noqa: E402


ACTION_MAP = {
    "sufficient": "answer",
    "missing": "retrieve-more",
    "conflicting": "report-conflict",
    "unanswerable": "abstain",
    "underspecified": "ask-clarification",
    "outdated": "retrieve-fresh-source",
}


def _load_features(path: Path, samples: dict) -> dict[str, dict]:
    """Load {sample_id: {features, metadata}} from pipeline JSON."""
    with path.open("rb") as f:
        raw = json.loads(f.read().decode("utf-8", "replace"))
    out = {}
    for r in raw:
        sid = r.get("sample_id")
        if not sid or "features" not in r:
            continue
        out[sid] = {
            "features": StateFeatures(**r["features"]),
            "num_claims": sum(
                len(a.get("claims", []))
                for a in r.get("candidate_answers", [])
            ),
            "time_sensitive": is_time_sensitive(samples[sid].question) if sid in samples else False,
        }
    return out


def _evaluate(
    features_map: dict[str, dict],
    gold: dict,
    thresholds: dict,
) -> tuple[float, dict]:
    """Return (action_accuracy, per_state_counts)."""
    correct = 0
    total = 0
    per_state = Counter()
    per_state_correct = Counter()
    for sid, fdata in features_map.items():
        if sid not in gold:
            continue
        gs = gold[sid].gold_state
        ga = gold[sid].gold_action
        pred_state = classify_state(
            fdata["features"],
            thresholds=thresholds,
            num_claims=fdata["num_claims"],
            time_sensitive=fdata["time_sensitive"],
        )
        pred_action = ACTION_MAP.get(pred_state, "abstain")
        per_state[gs] += 1
        if pred_action == ga:
            correct += 1
            per_state_correct[gs] += 1
        total += 1
    acc = correct / total if total else 0.0
    per_state_acc = {
        s: per_state_correct[s] / per_state[s] if per_state[s] else 0.0
        for s in per_state
    }
    return acc, per_state_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    features_map = _load_features(Path(args.results), gold)
    common = {sid for sid in features_map if sid in gold}
    print(f"Loaded {len(features_map)} results, {len(common)} matched to benchmark")

    # Grid
    coverage_grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    support_grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    conflict_grid = [0.1, 0.2, 0.3, 0.4]
    intent_grid = [0.1, 0.15, 0.2, 0.3]
    freshness_grid = [0.1, 0.15, 0.2, 0.3]
    unanswerable_cov_grid = [0.05, 0.1, 0.15, 0.2]
    unanswerable_sup_grid = [0.1, 0.2, 0.3]
    critical_need_grid = [0.3, 0.5, 0.6, 0.7]

    best_acc = 0.0
    best_t = {}
    total_combos = (
        len(coverage_grid) * len(support_grid) * len(conflict_grid)
        * len(intent_grid) * len(freshness_grid)
        * len(unanswerable_cov_grid) * len(unanswerable_sup_grid)
        * len(critical_need_grid)
    )
    print(f"Grid search: {total_combos} combinations")

    count = 0
    for cov, sup, conf, intent, fresh, ucov, usup, cn in itertools.product(
        coverage_grid, support_grid, conflict_grid,
        intent_grid, freshness_grid,
        unanswerable_cov_grid, unanswerable_sup_grid,
        critical_need_grid,
    ):
        t = {
            "coverage": cov,
            "support": sup,
            "conflict": conf,
            "disagreement": 0.5,
            "intent_ambiguity": intent,
            "freshness": fresh,
            "unanswerable_coverage": ucov,
            "unanswerable_support": usup,
            "critical_need": cn,
        }
        acc, _ = _evaluate(features_map, gold, t)
        if acc > best_acc:
            best_acc = acc
            best_t = dict(t)
        count += 1
        if count % 10000 == 0:
            print(f"  {count}/{total_combos} ... best so far: {best_acc:.3f}")

    # Evaluate best
    acc, per_state = _evaluate(features_map, gold, best_t)
    print(f"\nBest thresholds: ActionAcc={acc:.3f}")
    print(f"Thresholds: {json.dumps(best_t, indent=2)}")
    print(f"Per-state accuracy: {json.dumps(per_state, indent=2)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "action_accuracy": acc,
        "thresholds": best_t,
        "per_state_accuracy": per_state,
        "n_samples": len(common),
        "grid_size": total_combos,
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
