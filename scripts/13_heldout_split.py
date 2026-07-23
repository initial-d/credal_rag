"""Stratified 120-tune / 120-test split of the rule-classifier thresholds.

Addresses reviewer concern about in-sample threshold tuning by quantifying
the generalisation gap: tune the rule thresholds on a held-out 120-sample
half (20/state, stratified by gold_state with a fixed seed), then evaluate
on the 120-sample test half (20/state, disjoint). Reports per-state ActionAcc
and the gap vs. the in-sample 240-sample tune.

Usage:
    python scripts/13_heldout_split.py \
        --results data/results/oesc_full_rule.json \
        --benchmark data/benchmark/samples_full.json \
        --seed 0 \
        --out data/results/heldout_split_report.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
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
    with path.open("rb") as f:
        raw = json.loads(f.read().decode("utf-8", "replace"))
    out: dict[str, dict] = {}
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
    sample_ids: list[str],
    features_map: dict[str, dict],
    gold: dict,
    thresholds: dict,
):
    correct = 0
    total = 0
    per_state = Counter()
    per_state_correct = Counter()
    for sid in sample_ids:
        fdata = features_map.get(sid)
        if fdata is None or sid not in gold:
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


def _grid_search(sample_ids, features_map, gold):
    coverage_grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    support_grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    conflict_grid = [0.1, 0.2, 0.3, 0.4]
    intent_grid = [0.1, 0.15, 0.2, 0.3]
    freshness_grid = [0.1, 0.15, 0.2, 0.3]
    unanswerable_cov_grid = [0.05, 0.1, 0.15, 0.2]
    unanswerable_sup_grid = [0.1, 0.2, 0.3]
    critical_need_grid = [0.3, 0.5, 0.6, 0.7]

    best_acc = -1.0
    best_t: dict = {}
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
        acc, _ = _evaluate(sample_ids, features_map, gold, t)
        if acc > best_acc:
            best_acc = acc
            best_t = dict(t)
    return best_acc, best_t


def stratified_split(sample_ids, gold, seed: int, k: int = 20):
    """20 per state to tune, 20 per state to test (k=20). 6*20+6*20 = 240."""
    by_state: dict[str, list[str]] = defaultdict(list)
    for sid in sample_ids:
        s = gold.get(sid)
        if s is None:
            continue
        by_state[s.gold_state].append(sid)
    rng = random.Random(seed)
    tune, test = [], []
    for st, sids in sorted(by_state.items()):
        local = list(sids)
        rng.shuffle(local)
        tune.extend(local[:k])
        test.extend(local[k:2 * k])
    return tune, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    features_map = _load_features(Path(args.results), gold)
    common = sorted(sid for sid in features_map if sid in gold)
    print(f"Loaded {len(features_map)} results, {len(common)} matched to benchmark")

    tune_ids, test_ids = stratified_split(common, gold, seed=args.seed, k=20)
    print(f"Tune split: {len(tune_ids)} samples; Test split: {len(test_ids)} samples")

    # Sanity: per-state count
    tune_counts = Counter(gold[s].gold_state for s in tune_ids)
    test_counts = Counter(gold[s].gold_state for s in test_ids)
    print(f"Tune per-state: {dict(tune_counts)}")
    print(f"Test per-state: {dict(test_counts)}")

    print("\n=== Grid search on TUNE split ===")
    tune_acc, best_t = _grid_search(tune_ids, features_map, gold)
    print(f"Best tune ActionAcc: {tune_acc:.3f}")
    print(f"Best thresholds: {json.dumps(best_t, indent=2)}")

    print("\n=== Evaluate on TEST split (held-out) ===")
    test_acc, test_per_state = _evaluate(test_ids, features_map, gold, best_t)
    print(f"Held-out test ActionAcc: {test_acc:.3f}")
    print(f"Per-state ActionAcc: {json.dumps(test_per_state, indent=2)}")

    # Also re-evaluate tune-best on the full 240 for comparison
    print("\n=== Reference: in-sample 240-sample re-eval with the tune-best thresholds ===")
    full_acc, full_per_state = _evaluate(common, features_map, gold, best_t)
    print(f"Full 240 ActionAcc with tune-best: {full_acc:.3f}")

    report = {
        "seed": args.seed,
        "tune_split": {
            "n": len(tune_ids),
            "action_accuracy": tune_acc,
            "per_state_counts": dict(tune_counts),
        },
        "test_split": {
            "n": len(test_ids),
            "action_accuracy": test_acc,
            "per_state_accuracy": test_per_state,
            "per_state_counts": dict(test_counts),
        },
        "best_thresholds": best_t,
        "full_240_action_accuracy_with_tune_best": full_acc,
        "gap_tune_minus_test": tune_acc - test_acc,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
