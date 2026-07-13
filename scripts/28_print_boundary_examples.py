"""Print examples for boundary debugging without changing results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/oesc_real.json")
    ap.add_argument("--results", default="data/results/real/oesc_full_rule.json")
    ap.add_argument("--state", default="underspecified")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    samples = {s.id: s for s in load_benchmark(args.benchmark)}
    rows = json.load(open(args.results, "r", encoding="utf-8"))
    printed = 0
    for row in rows:
        sid = row.get("sample_id")
        sample = samples.get(sid)
        if sample is None or sample.gold_state != args.state:
            continue
        print("=" * 90)
        print(f"id={sid} gold={sample.gold_state} q={sample.question}")
        print("features:", row.get("features"))
        print("evidence:")
        for doc in sample.initial_evidence[:4]:
            print(f"- {doc.doc_id} | {doc.title}: {doc.text[:450]}")
        print("candidate answers:")
        for cand in row.get("candidate_answers", [])[:5]:
            print(f"- view={cand.get('evidence_view_idx')} conf={cand.get('confidence')} answer={cand.get('answer_text')[:300]}")
            for claim in cand.get("claims", [])[:3]:
                print(f"    claim: {claim.get('text')}")
        print("verifications:")
        for ver in row.get("verifications", [])[:8]:
            print(f"- {ver}")
        printed += 1
        if printed >= args.limit:
            break


if __name__ == "__main__":
    main()
