"""5-seed stratified 120-tune / 120-test split of the rule-classifier.

Wraps ``13_heldout_split.py`` to quantify variance across seeds.
Reports mean and std of (tune ActionAcc, test ActionAcc, tune-test gap)
across seeds 0..4 and writes a per-seed JSON.

Usage:
    python scripts/14_heldout_multiseed.py \
        --results data/results/oesc_full_rule.json \
        --benchmark data/benchmark/samples_full.json \
        --out data/results/heldout_multiseed_report.json \
        --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib
heldout = importlib.import_module("scripts.13_heldout_split") if False else None

# We can't import a module whose name starts with a digit, so reimplement
# the small bits we need here, reusing classifier code.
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


def _evaluate(sample_ids, features_map, gold, thresholds):
    correct = 0
    total = 0
    per_state = Counter()
    per_state_correct = Counter()
    for sid in sample_ids:
        fd = features_map.get(sid)
        if fd is None or sid not in gold:
            continue
        gs = gold[sid].gold_state
        ga = gold[sid].gold_action
        pred_state = classify_state(
            fd["features"],
            thresholds=thresholds,
            num_claims=fd["num_claims"],
            time_sensitive=fd["time_sensitive"],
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
    import itertools
    grids = {
        "coverage": [0.2, 0.3, 0.4, 0.5],
        "support": [0.2, 0.3, 0.4, 0.5],
        "conflict": [0.2, 0.3],
        "intent_ambiguity": [0.10, 0.15, 0.2, 0.3],
        "freshness": [0.10, 0.15, 0.2],
        "unanswerable_coverage": [0.05, 0.10, 0.15],
        "unanswerable_support": [0.10, 0.20, 0.30],
        "critical_need": [0.30, 0.50, 0.70],
    }
    keys = list(grids.keys())
    best_acc = -1.0
    best_t: dict = {}
    for combo in itertools.product(*[grids[k] for k in keys]):
        t = dict(zip(keys, combo))
        t["disagreement"] = 0.5
        acc, _ = _evaluate(sample_ids, features_map, gold, t)
        if acc > best_acc:
            best_acc = acc
            best_t = dict(t)
    return best_acc, best_t


def stratified_split(sample_ids, gold, seed: int, k: int = 20):
    import random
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    features_map = _load_features(Path(args.results), gold)
    common = sorted(sid for sid in features_map if sid in gold)
    print(f"Loaded {len(features_map)} results, {len(common)} matched to benchmark")

    per_seed = []
    for seed in args.seeds:
        tune_ids, test_ids = stratified_split(common, gold, seed=seed, k=20)
        tune_acc, best_t = _grid_search(tune_ids, features_map, gold)
        test_acc, test_per_state = _evaluate(test_ids, features_map, gold, best_t)
        gap = tune_acc - test_acc
        print(f"seed={seed}  tune={tune_acc:.3f}  test={test_acc:.3f}  gap={gap:+.3f}")
        per_seed.append({
            "seed": seed,
            "tune_acc": tune_acc,
            "test_acc": test_acc,
            "gap": gap,
            "test_per_state_acc": test_per_state,
            "best_thresholds": best_t,
        })

    tune_accs = [p["tune_acc"] for p in per_seed]
    test_accs = [p["test_acc"] for p in per_seed]
    gaps = [p["gap"] for p in per_seed]

    summary = {
        "n_seeds": len(args.seeds),
        "tune_mean": statistics.mean(tune_accs),
        "tune_std": statistics.pstdev(tune_accs),
        "test_mean": statistics.mean(test_accs),
        "test_std": statistics.pstdev(test_accs),
        "gap_mean": statistics.mean(gaps),
        "gap_std": statistics.pstdev(gaps),
        "per_seed": per_seed,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nTune {summary['tune_mean']:.3f} ± {summary['tune_std']:.3f}")
    print(f"Test {summary['test_mean']:.3f} ± {summary['test_std']:.3f}")
    print(f"Gap  {summary['gap_mean']:+.3f} ± {summary['gap_std']:.3f}")
    print(f"Report -> {out}")


if __name__ == "__main__":
    main()
