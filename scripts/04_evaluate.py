"""Evaluate OESC-RAG and baselines against the benchmark — full 6-state version.

Prints a comparison table, per-state breakdown, confusion matrix, and the new
full-version metrics (clarification trigger, freshness detection, cost-utility).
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

    # Rounds (full version)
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

    clar = None
    if d.get("clarification"):
        clar = ClarificationQuestion(**d["clarification"])
    conf_rep = None
    if d.get("conflict_report"):
        conf_rep = ConflictReport(**d["conflict_report"])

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
        conflict_report=conf_rep,
        rounds=rounds,
        cost=d.get("cost") or {},
        method=d.get("method", "unknown"),
        metadata=d.get("metadata", {}),
    )


def _load_results(path: str) -> list[PipelineResult]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for d in data:
        if "error" in d or "features" not in d:
            continue
        out.append(_result_from_dict(d))
    return out


def _print_table(rows: list[dict], cols: list[str]) -> None:
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--out", default="data/results/evaluation_report_full.json")
    parser.add_argument("--ids-file", default=None, help="Optional JSON file with train_ids/test_ids for held-out evaluation.")
    parser.add_argument("--ids-key", default="test_ids", help="Key inside --ids-file to evaluate, default: test_ids.")
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    eval_ids = None
    if args.ids_file:
        with open(args.ids_file, "r", encoding="utf-8") as f:
            split = json.load(f)
        eval_ids = set(split[args.ids_key])
        gold = {sid: g for sid, g in gold.items() if sid in eval_ids}

    results_dir = Path(args.results_dir)
    files = {
        "oesc-rule": results_dir / "oesc_full_rule.json",
        "oesc-credal": results_dir / "oesc_full_credal.json",
        "vanilla": results_dir / "vanilla_results.json",
        "self-consistency": results_dir / "self_consistency_results.json",
        "verifier-only": results_dir / "verifier_only_results.json",
        "direct-llm": results_dir / "direct_llm_results.json",
        "verifier-heuristic": results_dir / "verifier_heuristic_results.json",
        "agentic-rag": results_dir / "agentic_rag_results.json",
        "adaptive-rag": results_dir / "adaptive_rag_results.json",
        "llm-classifier": results_dir / "llm_classifier_results.json",
    }

    report: dict[str, dict] = {}
    table_rows: list[dict] = []
    cols = [
        "method", "n", "action_acc", "state_acc", "FAR", "OAR", "UCR", "CSAR",
        "clar_acc", "fresh_acc", "retr_succ", "utility",
    ]
    for method, path in files.items():
        if not path.exists():
            print(f"[skip] {method}: {path} not found")
            continue
        results = [r for r in _load_results(str(path)) if r.sample_id in gold]
        if not results:
            print(f"[skip] {method}: 0 matching samples after filtering")
            continue
        summary = summarize(results, gold)
        report[method] = summary
        table_rows.append(
            {
                "method": method,
                "n": summary["n"],
                "action_acc": f"{summary['action_accuracy']:.3f}",
                "state_acc": f"{summary['state_accuracy']:.3f}",
                "FAR": f"{summary['false_answer_rate']:.3f}",
                "OAR": f"{summary['over_abstention_rate']:.3f}",
                "UCR": f"{summary['unsupported_claim_rate']:.3f}",
                "CSAR": f"{summary['correct_supported_answer_rate']:.3f}",
                "clar_acc": f"{summary.get('clarification_trigger_accuracy', 0.0):.3f}",
                "fresh_acc": f"{summary.get('freshness_detection_accuracy', 0.0):.3f}",
                "retr_succ": f"{summary.get('targeted_retrieval_success_rate', 0.0):.3f}",
                "utility": f"{summary.get('cost_adjusted_utility', 0.0):.3f}",
            }
        )

    if table_rows:
        _print_table(table_rows, cols)
    else:
        print("No results to evaluate.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nFull report -> {out_path}")

    # Per-state breakdown for each OESC variant
    for oesc_key in ("oesc-rule", "oesc-credal"):
        if oesc_key not in report:
            continue
        print(f"\n{oesc_key} per-state F1:")
        for cls, m in sorted(report[oesc_key]["per_class_state"].items()):
            print(
                f"  {cls:<16} P={m['precision']:.2f} R={m['recall']:.2f} "
                f"F1={m['f1']:.2f} (n={m['support']})"
            )

        # Confusion matrix
        print(f"\n{oesc_key} state confusion matrix (rows=gold, cols=pred):")
        cm = report[oesc_key]["confusion_state"]
        classes = sorted(cm.keys())
        header = "            " + " ".join(c[:8].rjust(9) for c in classes)
        print(header)
        for r in classes:
            row = " ".join(str(cm[r].get(c, 0)).rjust(9) for c in classes)
            print(f"  {r[:10].ljust(10)} {row}")


if __name__ == "__main__":
    main()
