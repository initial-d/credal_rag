"""Re-classify pipeline results with updated rule, learned, or credal controllers.

Reads a pipeline result file, rewrites predicted_state and predicted_action
using the specified controller, writes back in place.

Usage:
    PYTHONUTF8=1 python scripts/09_reclassify.py \
        --results data/results/oesc_full_rule.json --controller rule
    PYTHONUTF8=1 python scripts/09_reclassify.py \
        --results data/results/oesc_full_learned.json --controller learned
    PYTHONUTF8=1 python scripts/09_reclassify.py \
        --results data/results/oesc_full_hybrid.json --controller hybrid
    PYTHONUTF8=1 python scripts/09_reclassify.py \
        --results data/results/oesc_full_rule.json --controller credal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.rule_classifier import classify_state  # noqa: E402
from oesc_rag.controller.learned_classifier import LearnedClassifier  # noqa: E402
from oesc_rag.controller.credal_controller import CredalEvidenceController  # noqa: E402
from oesc_rag.types import STATE_TO_ACTION, StateFeatures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--controller", choices=["rule", "learned", "hybrid", "credal"], required=True)
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--model-path", default="data/models/state_classifier_logistic.pkl")
    args = parser.parse_args()

    with open(args.results, "rb") as f:
        data = json.loads(f.read().decode("utf-8", "replace"))

    # Load benchmark for time_sensitive flag
    from oesc_rag.data.build_benchmark import load_benchmark
    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    learned = None
    if args.controller in ("learned", "hybrid"):
        learned = LearnedClassifier()
        learned.load(args.model_path)
    credal = CredalEvidenceController()

    changed = 0
    for r in data:
        sid = r["sample_id"]
        feats = StateFeatures(**r["features"])
        sample = gold.get(sid)
        time_sensitive = sample.time_sensitive if sample else False
        num_claims = sum(len(a.get("claims", [])) for a in r.get("candidate_answers", []))
        rounds = r.get("rounds") or []
        cur_round_idx = rounds[-1].get("round_idx", 0) if rounds else 0
        prev_feats = None
        for rr in reversed(rounds[:-1]):
            if rr.get("features"):
                prev_feats = StateFeatures(**rr["features"])
                break

        if args.controller == "rule":
            new_state = classify_state(feats, num_claims=num_claims, time_sensitive=time_sensitive)
        elif args.controller == "learned":
            # Mirror the pipeline _classify guard: no verifiable claims -> unanswerable
            if num_claims == 0:
                new_state = "unanswerable"
            else:
                new_state = learned.predict(feats)
        elif args.controller == "credal":
            new_state = credal.predict(
                feats,
                previous_features=prev_feats,
                time_sensitive=time_sensitive,
                num_claims=num_claims,
                round_idx=cur_round_idx,
            )
        else:  # hybrid
            # Rule override for outdated, then the learned head (with the same
            # no-claims guard the live pipeline applies before learned.predict).
            if time_sensitive and feats.freshness < 0.15:
                new_state = "outdated"
            elif num_claims == 0:
                new_state = "unanswerable"
            else:
                new_state = learned.predict(feats)

        new_action = STATE_TO_ACTION.get(new_state, "abstain")
        if r["predicted_state"] != new_state:
            changed += 1
        r["predicted_state"] = new_state
        r["predicted_action"] = new_action

    out = Path(args.results)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Re-classified {len(data)} samples, {changed} changed -> {out}")


if __name__ == "__main__":
    main()
