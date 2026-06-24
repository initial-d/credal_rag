"""Evaluate cross-source robustness across four backbones on the same 240-sample
benchmark with the same rule-controller thresholds (deepseek-v3-tuned).

Backbones:
  * deepseek-v3              (in-sample; benchmark perturb-judge)
  * alibaba/qwen-3.5-35b-a3b (existing cross-source)
  * moonshot/kimi-k2.5       (NEW)
  * google/gemini-3-flash-preview (NEW)

Produces data/results/cross_source_full_report.json with per-backbone metrics
and per-state F1 for the appendix table.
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
    if not path.exists():
        print(f"[warn] missing {path}")
        return []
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
    parser.add_argument("--gpt5nano", default="data/results/cross_gpt5nano_rule.json")
    parser.add_argument("--gemini", default="data/results/cross_gemini_rule.json")
    parser.add_argument("--out", default="data/results/cross_source_full_report.json")
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    runs = {
        "deepseek-v3": _load_results(Path(args.deepseek)),
        "qwen-3.5-35b": _load_results(Path(args.qwen)),
        "gpt-5-nano": _load_results(Path(args.gpt5nano)),
        "gemini-3-flash-preview": _load_results(Path(args.gemini)),
    }

    summaries = {name: summarize(rs, gold) for name, rs in runs.items() if rs}

    keys = [
        "action_accuracy", "state_accuracy",
        "false_answer_rate", "over_abstention_rate",
        "unsupported_claim_rate", "correct_supported_answer_rate",
        "clarification_trigger_accuracy", "freshness_detection_accuracy",
        "cost_adjusted_utility",
    ]

    names = list(summaries.keys())
    print("\n=== Cross-source comparison (rule controller, deepseek thresholds) ===")
    header = f"{'Metric':<35}" + "".join(f"{n:>18}" for n in names)
    print(header)
    for k in keys:
        row = f"{k:<35}"
        for n in names:
            v = float(summaries[n].get(k, 0.0))
            row += f"{v:>18.3f}"
        print(row)

    print("\n=== Per-state F1 ===")
    if names:
        ref_states = sorted(summaries[names[0]]["per_class_state"].keys())
    else:
        ref_states = []
    header = f"{'state':<16}" + "".join(f"{n:>18}" for n in names)
    print(header)
    for s in ref_states:
        row = f"{s:<16}"
        for n in names:
            v = float(summaries[n]["per_class_state"].get(s, {}).get("f1", 0.0))
            row += f"{v:>18.3f}"
        print(row)

    n_samples = {name: len(rs) for name, rs in runs.items() if rs}
    report = {
        "n_samples": n_samples,
        "summaries": summaries,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
