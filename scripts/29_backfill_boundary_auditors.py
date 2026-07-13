"""Backfill boundary-auditor features into existing result logs.

The auditors use only runtime-visible fields: question text, initial evidence,
candidate answers, information needs, and claim verifications. They do not read
gold state/action labels except for optional summary printing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.boundary_auditor import (  # noqa: E402
    criterion_ambiguity_score,
    strict_sufficiency_score,
)
from oesc_rag.types import CandidateAnswer, Claim, ClaimVerification, InformationNeed  # noqa: E402


def _answers(row: dict) -> list[CandidateAnswer]:
    out = []
    for ans in row.get("candidate_answers", []):
        out.append(
            CandidateAnswer(
                answer_text=ans.get("answer_text", ""),
                claims=[Claim(**c) for c in ans.get("claims", [])],
                confidence=float(ans.get("confidence", 0.0)),
                evidence_view_idx=int(ans.get("evidence_view_idx", 0)),
                missing_info=ans.get("missing_info"),
            )
        )
    return out


def _needs(row: dict) -> list[InformationNeed]:
    return [InformationNeed(**n) for n in row.get("information_needs", [])]


def _verifications(row: dict) -> list[ClaimVerification]:
    return [ClaimVerification(**v) for v in row.get("verifications", [])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/oesc_real.json")
    ap.add_argument("--input", default="data/results/real/oesc_full_rule.json")
    ap.add_argument("--output", default="data/results/real/oesc_full_rule_boundary.json")
    args = ap.parse_args()

    samples = {s.id: s for s in load_benchmark(args.benchmark)}
    rows = json.load(open(args.input, "r", encoding="utf-8"))
    summary: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    out = []
    for row in rows:
        sid = row.get("sample_id")
        sample = samples.get(sid)
        if not sample or "features" not in row:
            out.append(row)
            continue
        answers = _answers(row)
        needs = _needs(row)
        verifications = _verifications(row)
        criterion = criterion_ambiguity_score(
            sample.question,
            sample.initial_evidence,
            answers,
            verifications,
        )
        strict = strict_sufficiency_score(
            sample.question,
            needs,
            sample.initial_evidence,
            answers,
            verifications,
        )
        row2 = dict(row)
        feats = dict(row.get("features", {}))
        feats["criterion_ambiguity"] = criterion
        feats["strict_sufficiency"] = strict
        row2["features"] = feats
        row2.setdefault("metadata", {})
        row2["metadata"]["boundary_auditors"] = "heuristic-v1"
        out.append(row2)
        summary[sample.gold_state]["criterion_ambiguity"].append(criterion)
        summary[sample.gold_state]["strict_sufficiency"].append(strict)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for state in sorted(summary):
        bits = []
        for key, vals in summary[state].items():
            mean = sum(vals) / len(vals) if vals else 0.0
            bits.append(f"{key}={mean:.3f}")
        print(f"{state:<16} n={len(next(iter(summary[state].values())))} {' '.join(bits)}")


if __name__ == "__main__":
    main()
