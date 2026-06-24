"""Ablation: remove critical_need_recall by resetting it to 1.0 (default).

Produces a new result file with critical_need_recall=1.0 for every sample,
then reclassifies using the hybrid controller and evaluates.

This shows what happens when the 9th feature is absent — the system
should revert to the v1 MISSING F1=0.00 behaviour.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.rule_classifier import classify_state  # noqa: E402
from oesc_rag.controller.learned_classifier import LearnedClassifier  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402
from oesc_rag.types import (  # noqa: E402
    CandidateAnswer,
    Claim,
    ClaimVerification,
    InformationNeed,
    PipelineResult,
    StateFeatures,
)


STATE_TO_ACTION = {
    "sufficient": "answer",
    "missing": "retrieve-more",
    "conflicting": "report-conflict",
    "unanswerable": "abstain",
    "underspecified": "ask-clarification",
    "outdated": "retrieve-fresh-source",
}


def _result_from_dict(d: dict) -> PipelineResult:
    feats = StateFeatures(**d["features"])
    cands = []
    for a in d.get("candidate_answers", []):
        claims = [Claim(**c) for c in a.get("claims", [])]
        cands.append(
            CandidateAnswer(
                answer_text=a.get("answer_text", ""),
                claims=claims,
                confidence=a.get("confidence", 0.5),
                evidence_view_idx=a.get("evidence_view_idx", 0),
                missing_info=a.get("missing_info"),
            )
        )
    verifs = [ClaimVerification(**v) for v in d.get("verifications", [])]
    needs = [InformationNeed(**n) for n in d.get("information_needs", [])]
    return PipelineResult(
        sample_id=d["sample_id"],
        predicted_state=d["predicted_state"],
        predicted_action=d["predicted_action"],
        features=feats,
        candidate_answers=cands,
        verifications=verifs,
        information_needs=needs,
        final_answer=d.get("final_answer"),
        rounds=[],
        cost=d.get("cost") or {},
        method=d.get("method", "oesc-ablate-ccrit"),
        metadata=d.get("metadata", {}),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results/oesc_full_hybrid.json")
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--model-path", default="data/models/learned_classifier_xgboost.pkl")
    ap.add_argument("--out", default="data/results/ablation_no_ccrit.json")
    ap.add_argument("--report", default="data/results/ablation_no_ccrit_report.json")
    args = ap.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        results = json.loads(f.read())

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    # Load learned classifier (use it for hybrid -- mirror script 04)
    learned = LearnedClassifier()
    learned.load(args.model_path)

    ablated = []
    for r in results:
        r2 = copy.deepcopy(r)
        # Reset critical_need_recall to 1.0 (default = no signal)
        r2["features"]["critical_need_recall"] = 1.0

        feats = StateFeatures(**{
            k: v for k, v in r2["features"].items()
            if k in StateFeatures.__dataclass_fields__
        })

        # Hybrid: rule override for outdated, learned for rest
        sample = gold.get(r2["sample_id"])
        time_sensitive = bool(sample.time_sensitive) if sample else False

        if time_sensitive and feats.freshness < 0.15:
            state = "outdated"
        else:
            # Count claims for unanswerable shortcut consistency with rule branch
            n_claims = sum(len(a.get("claims", [])) for a in r2.get("candidate_answers", []))
            if n_claims == 0:
                state = "unanswerable"
            else:
                state = learned.predict(feats)

        r2["predicted_state"] = state
        r2["predicted_action"] = STATE_TO_ACTION.get(state, "abstain")
        ablated.append(r2)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ablated, f, indent=2, ensure_ascii=False)

    # Evaluate
    pr = [_result_from_dict(r) for r in ablated if r["sample_id"] in gold]
    report = summarize(pr, gold)

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    per_class = report.get("per_class_state", {})
    print("\n=== -Ccrit ablation (hybrid with critical_need_recall=1.0) ===")
    print(f"ActionAcc: {report.get('action_accuracy'):.3f}")
    print(f"FAR:       {report.get('false_answer_rate'):.3f}")
    print(f"UCR:       {report.get('unsupported_claim_rate'):.3f}")
    print(f"CSAR:      {report.get('correct_supported_answer_rate'):.3f}")
    print(f"Utility:   {report.get('cost_adjusted_utility'):.3f}")
    print("\nPer-state F1:")
    for s in STATE_TO_ACTION.keys():
        m = per_class.get(s, {})
        f1 = m.get("f1", 0.0)
        p = m.get("precision", 0.0)
        r = m.get("recall", 0.0)
        n = m.get("support", 0)
        print(f"  {s:16s} P={p:.2f} R={r:.2f} F1={f1:.2f} (n={n})")


if __name__ == "__main__":
    main()
