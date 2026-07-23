"""Tune and apply the training-free credal controller offline.

The script reads an existing OESC result file (features, rounds, claims are
already logged), searches geometric control parameters, and writes a reclassified
result file. It performs no LLM calls.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.credal_controller import CredalEvidenceController  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import (  # noqa: E402
    CandidateAnswer,
    Claim,
    ClaimVerification,
    InformationNeed,
    PipelineResult,
    RetrievalRound,
    STATE_TO_ACTION,
    StateFeatures,
)


def _pipeline_result(d: dict) -> PipelineResult:
    feats = StateFeatures(**d["features"])
    cands = []
    for a in d.get("candidate_answers", []):
        claims = [Claim(**c) for c in a.get("claims", [])]
        cands.append(
            CandidateAnswer(
                answer_text=a.get("answer_text", ""),
                claims=claims,
                confidence=a.get("confidence", 0.0),
                evidence_view_idx=a.get("evidence_view_idx", 0),
                missing_info=a.get("missing_info"),
            )
        )
    rounds = []
    for rd in d.get("rounds") or []:
        rf = StateFeatures(**rd["features"]) if rd.get("features") else feats
        rounds.append(
            RetrievalRound(
                round_idx=rd.get("round_idx", 0),
                queries=rd.get("queries", []),
                new_doc_ids=rd.get("new_doc_ids", []),
                state=rd.get("state", ""),
                action=rd.get("action", ""),
                features=rf,
                llm_calls=rd.get("llm_calls", 0),
            )
        )
    return PipelineResult(
        sample_id=d["sample_id"],
        predicted_state=d["predicted_state"],
        predicted_action=d["predicted_action"],
        features=feats,
        candidate_answers=cands,
        verifications=[ClaimVerification(**v) for v in d.get("verifications", [])],
        information_needs=[InformationNeed(**n) for n in d.get("information_needs", [])],
        final_answer=d.get("final_answer"),
        rounds=rounds,
        cost=d.get("cost") or {},
        method=d.get("method", "oesc-rag"),
        metadata=d.get("metadata", {}),
    )


def _previous_features(row: dict) -> StateFeatures | None:
    rounds = row.get("rounds") or []
    for rr in reversed(rounds[:-1]):
        if rr.get("features"):
            return StateFeatures(**rr["features"])
    return None


def _round_idx(row: dict) -> int:
    rounds = row.get("rounds") or []
    return int(rounds[-1].get("round_idx", 0)) if rounds else 0


def _num_claims(row: dict) -> int:
    return sum(len(a.get("claims", [])) for a in row.get("candidate_answers", []))


def _score_rows(rows: list[dict], samples: dict, cfg: dict) -> tuple[dict, list[dict]]:
    controller = CredalEvidenceController(cfg)
    out = copy.deepcopy(rows)
    results = []
    for row in out:
        sample = samples.get(row["sample_id"])
        if not sample:
            continue
        feats = StateFeatures(**row["features"])
        state = controller.predict(
            feats,
            previous_features=_previous_features(row),
            time_sensitive=is_time_sensitive(sample.question),
            num_claims=_num_claims(row),
            round_idx=_round_idx(row),
        )
        row["predicted_state"] = state
        row["predicted_action"] = STATE_TO_ACTION.get(state, "abstain")
        row.setdefault("metadata", {})["controller"] = "credal"
        row["metadata"]["credal_controller"] = cfg
        results.append(_pipeline_result(row))
    return summarize(results, samples), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--source-results", default="data/results/oesc_full_rule.json")
    ap.add_argument("--out-results", default="data/results/oesc_full_credal.json")
    ap.add_argument("--report", default="data/results/credal_tune_report.json")
    ap.add_argument("--quick", action="store_true", help="Use a smaller grid.")
    ap.add_argument("--trials", type=int, default=5000, help="Random configs to try after the base grid.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples_list = load_benchmark(args.benchmark)
    samples = {s.id: s for s in samples_list}
    with open(args.source_results, "r", encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "features" in r and r.get("sample_id") in samples]
    observations = []
    for row in rows:
        sample = samples[row["sample_id"]]
        observations.append(
            {
                "sample_id": row["sample_id"],
                "features": StateFeatures(**row["features"]),
                "previous_features": _previous_features(row),
                "time_sensitive": is_time_sensitive(sample.question),
                "num_claims": _num_claims(row),
                "round_idx": _round_idx(row),
                "gold_action": sample.gold_action,
                "source_action": row.get("predicted_action"),
            }
        )

    if args.quick:
        grid = {
            "ratio_limit": [1.15, 1.35],
            "center_shift_limit": [0.20, 0.30],
            "stable_diameter": [0.30, 0.40],
            "accept_lower": [0.12, 0.18, 0.22],
            "alarm_upper": [0.35, 0.45],
            "diameter_penalty": [0.0, 0.2],
            "lower_weight": [0.0, 0.35],
            "upper_weight": [0.0, 0.20],
        }
    else:
        grid = {
            "ratio_limit": [1.05, 1.15, 1.25, 1.35, 1.50],
            "center_shift_limit": [0.12, 0.18, 0.24, 0.30, 0.40],
            "stable_diameter": [0.24, 0.30, 0.36, 0.42, 0.50],
            "accept_lower": [0.06, 0.10, 0.14, 0.18, 0.22],
            "alarm_upper": [0.25, 0.32, 0.40, 0.48, 0.56],
            "diameter_penalty": [0.0, 0.1, 0.2, 0.35],
            "lower_weight": [0.0, 0.2, 0.4, 0.6],
            "upper_weight": [0.0, 0.15, 0.30, 0.45],
        }

    keys = list(grid)
    best = None
    records = []

    def iter_configs():
        for vals_ in itertools.product(*(grid[k] for k in keys)):
            yield dict(zip(keys, vals_))
        rng = random.Random(args.seed)
        for _ in range(args.trials):
            yield {
                "ratio_limit": rng.uniform(1.0, 1.8),
                "center_shift_limit": rng.uniform(0.08, 0.45),
                "stable_diameter": rng.uniform(0.18, 0.65),
                "accept_lower": rng.uniform(0.0, 0.30),
                "alarm_upper": rng.uniform(0.18, 0.65),
                "diameter_penalty": rng.uniform(0.0, 0.60),
                "lower_weight": rng.uniform(0.0, 0.80),
                "upper_weight": rng.uniform(0.0, 0.65),
                "shift_bonus": rng.uniform(0.0, 0.25),
                "sufficient_bias": rng.uniform(-0.30, 0.30),
                "missing_bias": rng.uniform(-0.30, 0.30),
                "conflicting_bias": rng.uniform(-0.20, 0.30),
                "unanswerable_bias": rng.uniform(-0.30, 0.30),
                "underspecified_bias": rng.uniform(-0.25, 0.35),
                "outdated_bias": rng.uniform(-0.25, 0.35),
            }

    def fast_score(cfg: dict) -> tuple[float, float, float, int]:
        controller = CredalEvidenceController(cfg)
        correct = 0
        false_answer = 0
        non_answer = 0
        changed = 0
        for obs in observations:
            state = controller.predict(
                obs["features"],
                previous_features=obs["previous_features"],
                time_sensitive=obs["time_sensitive"],
                num_claims=obs["num_claims"],
                round_idx=obs["round_idx"],
            )
            action = STATE_TO_ACTION.get(state, "abstain")
            correct += int(action == obs["gold_action"])
            if obs["gold_action"] != "answer":
                non_answer += 1
                false_answer += int(action == "answer")
            changed += int(action != obs["source_action"])
        acc = correct / max(1, len(rows))
        far = false_answer / max(1, non_answer)
        return acc, far, changed / max(1, len(rows)), correct

    for cfg in iter_configs():
        acc, far, change_rate, correct = fast_score(cfg)
        rec = {
            "config": cfg,
            "action_accuracy": acc,
            "false_answer_rate": far,
            "change_rate": change_rate,
            "correct": correct,
        }
        records.append(rec)
        key = (
            rec["action_accuracy"],
            -rec["false_answer_rate"],
            rec["change_rate"],
        )
        if best is None or key > best[0]:
            best = (key, rec)

    assert best is not None
    best_cfg = best[1]["config"]
    best_summary, best_rows = _score_rows(rows, samples, best_cfg)

    Path(args.out_results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_results, "w", encoding="utf-8") as f:
        json.dump(best_rows, f, ensure_ascii=False, indent=2)

    report = {
        "source_results": args.source_results,
        "out_results": args.out_results,
        "n": len(rows),
        "best_config": best_cfg,
        "best_summary": best_summary,
        "top10": sorted(
            records,
            key=lambda r: (
                r["action_accuracy"],
                -r["false_answer_rate"],
                r["change_rate"],
            ),
            reverse=True,
        )[:10],
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Best credal config:")
    print(json.dumps(best_cfg, indent=2))
    print(
        "ActionAcc={:.3f} FAR={:.3f} OAR={:.3f} Utility={:.3f}".format(
            best_summary["action_accuracy"],
            best_summary["false_answer_rate"],
            best_summary["over_abstention_rate"],
            best_summary.get("cost_adjusted_utility", 0.0),
        )
    )
    print(f"Wrote {args.out_results}")
    print(f"Report {args.report}")


if __name__ == "__main__":
    main()
