"""Evaluate the cross-source Qwen-backbone OESC-rule run and compare against
the deepseek-v3 OESC-rule run on the same benchmark.

Produces a small report at data/results/cross_source_report.json with the
key metrics and per-state F1 for both backbones, plus the deltas.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402
from oesc_rag.types import (  # noqa: E402
    CandidateAnswer,
    Claim,
    ClaimVerification,
    ClarificationQuestion,
    ConflictReport,
    InformationNeed,
    PipelineResult,
    RetrievalRound,
    StateFeatures,
)


def _result_from_dict(d: dict) -> PipelineResult:
    feats = StateFeatures(**d["features"])
    cands = []
    for a in d["candidate_answers"]:
        claims = [Claim(**c) for c in a["claims"]]
        cands.append(
            CandidateAnswer(
                answer_text=a["answer_text"],
                claims=claims,
                confidence=a["confidence"],
                evidence_view_idx=a["evidence_view_idx"],
                missing_info=a.get("missing_info"),
            )
        )
    verifs = [ClaimVerification(**v) for v in d.get("verifications", [])]
    needs = [InformationNeed(**n) for n in d.get("information_needs", [])]
    rounds = []
    for rd in d.get("rounds") or []:
        rf = StateFeatures(**rd["features"]) if rd.get("features") else feats
        rounds.append(
            RetrievalRound(
                round_idx=rd["round_idx"],
                queries=rd.get("queries", []),
                new_doc_ids=rd.get("new_doc_ids", []),
                state=rd.get("state", ""),
                action=rd.get("action", ""),
                features=rf,
                llm_calls=rd.get("llm_calls", 0),
            )
        )
    clar = ClarificationQuestion(**d["clarification"]) if d.get("clarification") else None
    cr = ConflictReport(**d["conflict_report"]) if d.get("conflict_report") else None
    return PipelineResult(
        sample_id=d["sample_id"],
        predicted_state=d["predicted_state"],
        predicted_action=d["predicted_action"],
        features=feats,
        candidate_answers=cands,
        verifications=verifs,
        information_needs=needs,
        final_answer=d.get("final_answer"),
        clarification=clar,
        conflict_report=cr,
        rounds=rounds,
        cost=d.get("cost") or {},
        method=d.get("method", "unknown"),
        metadata=d.get("metadata", {}),
    )


def _load_results(path: Path) -> list[PipelineResult]:
    with path.open("rb") as f:
        raw = f.read()
    data = json.loads(raw.decode("utf-8", "replace"))
    out: list[PipelineResult] = []
    for d in data:
        if "error" in d or "features" not in d:
            continue
        try:
            out.append(_result_from_dict(d))
        except (KeyError, TypeError) as e:
            print(f"[warn] failed to parse result for {d.get('sample_id', '?')}: {e}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--deepseek", default="data/results/oesc_full_rule.json")
    parser.add_argument("--qwen", default="data/results/cross_qwen35b_rule.json")
    parser.add_argument("--out", default="data/results/cross_source_report.json")
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    ds_results = [r for r in _load_results(Path(args.deepseek)) if r.sample_id in gold]
    qw_results = [r for r in _load_results(Path(args.qwen)) if r.sample_id in gold]
    common_ids = {r.sample_id for r in ds_results} & {r.sample_id for r in qw_results}
    ds_results = [r for r in ds_results if r.sample_id in common_ids]
    qw_results = [r for r in qw_results if r.sample_id in common_ids]
    print(f"deepseek: {len(ds_results)} | qwen: {len(qw_results)} | common: {len(common_ids)}")

    ds_summary = summarize(ds_results, gold)
    qw_summary = summarize(qw_results, gold)

    keys = [
        "action_accuracy", "state_accuracy",
        "false_answer_rate", "over_abstention_rate",
        "unsupported_claim_rate", "correct_supported_answer_rate",
        "clarification_trigger_accuracy", "freshness_detection_accuracy",
        "cost_adjusted_utility",
    ]
    print("\n=== Cross-source comparison (rule controller) ===")
    print(f"{'Metric':<35} {'deepseek-v3':>13} {'qwen-3.5-35b-a3b':>14} {'delta':>10}")
    for k in keys:
        d = float(ds_summary.get(k, 0.0))
        q = float(qw_summary.get(k, 0.0))
        print(f"{k:<35} {d:>13.3f} {q:>14.3f} {(q-d):>+10.3f}")

    print("\n=== Per-state F1 ===")
    states = sorted(ds_summary["per_class_state"].keys())
    print(f"{'state':<16} {'deepseek-v3':>13} {'qwen-3.5-35b-a3b':>14} {'delta':>10}")
    for s in states:
        d = float(ds_summary["per_class_state"][s]["f1"])
        q = float(qw_summary["per_class_state"].get(s, {}).get("f1", 0.0))
        print(f"{s:<16} {d:>13.3f} {q:>14.3f} {(q-d):>+10.3f}")

    report = {
        "common_samples": sorted(common_ids),
        "n": len(common_ids),
        "deepseek": ds_summary,
        "qwen": qw_summary,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
