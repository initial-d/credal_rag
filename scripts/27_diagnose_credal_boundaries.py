"""Diagnose no-leakage credal boundary errors from logged features."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402


FEATURES = [
    "need_coverage",
    "answer_support",
    "critical_need_recall",
    "source_conflict",
    "answer_disagreement",
    "claim_disagreement",
    "freshness",
    "intent_ambiguity",
    "retrieval_novelty",
]


def _mean(vals: list[float]) -> float:
    return statistics.mean(vals) if vals else 0.0


def _fmt(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    vals = sorted(vals)
    mid = vals[len(vals) // 2]
    return f"mean={_mean(vals):.3f} med={mid:.3f} min={vals[0]:.3f} max={vals[-1]:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/oesc_real.json")
    ap.add_argument("--features-results", default="data/results/real/oesc_full_rule.json")
    ap.add_argument("--pred-results", default="data/results/real/oesc_full_credal.json")
    ap.add_argument("--split", default="data/results/real/credal_memory_split.json")
    ap.add_argument("--ids-key", default="train_ids")
    args = ap.parse_args()

    samples = {s.id: s for s in load_benchmark(args.benchmark)}
    rows = json.load(open(args.features_results, "r", encoding="utf-8"))
    by_id = {r["sample_id"]: r for r in rows if "features" in r}
    preds = {
        r["sample_id"]: r
        for r in json.load(open(args.pred_results, "r", encoding="utf-8"))
        if "predicted_state" in r
    }
    split = json.load(open(args.split, "r", encoding="utf-8"))
    ids = [sid for sid in split[args.ids_key] if sid in by_id and sid in samples]

    print(f"Loaded {len(ids)} ids from {args.ids_key}")
    print("\nGold-state feature summaries")
    for state in sorted({samples[sid].gold_state for sid in ids}):
        sids = [sid for sid in ids if samples[sid].gold_state == state]
        print(f"\n[{state}] n={len(sids)}")
        for feat in FEATURES:
            vals = [float(by_id[sid]["features"].get(feat, 0.0)) for sid in sids]
            print(f"  {feat:<22} {_fmt(vals)}")

    if preds:
        print("\nPrediction confusion on selected ids")
        cm: dict[str, Counter] = defaultdict(Counter)
        for sid in ids:
            if sid not in preds:
                continue
            cm[samples[sid].gold_state][preds[sid]["predicted_state"]] += 1
        states = sorted(cm)
        print("gold -> predicted")
        for state in states:
            print(f"  {state:<16} {dict(cm[state])}")

    print("\nUseful two-feature slices")
    focus = {"sufficient", "underspecified", "conflicting", "missing"}
    for state in sorted(focus):
        sids = [sid for sid in ids if samples[sid].gold_state == state]
        vals = []
        for sid in sids:
            f = by_id[sid]["features"]
            vals.append(
                (
                    float(f.get("intent_ambiguity", 0.0)),
                    float(f.get("source_conflict", 0.0)),
                    float(f.get("critical_need_recall", 0.0)),
                    float(f.get("answer_support", 0.0)),
                )
            )
        if not vals:
            continue
        print(
            f"{state:<16} intent {_fmt([v[0] for v in vals])} | "
            f"conflict {_fmt([v[1] for v in vals])} | "
            f"crit {_fmt([v[2] for v in vals])} | support {_fmt([v[3] for v in vals])}"
        )


if __name__ == "__main__":
    main()
