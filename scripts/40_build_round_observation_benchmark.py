"""Materialize the documents actually visible after each logged round."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_round_module():
    path = ROOT / "scripts/39_round_aligned_representation_test.py"
    spec = importlib.util.spec_from_file_location("round_aligned", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROUND = _load_round_module()

STATE_TO_ACTION = {
    "sufficient": "answer",
    "missing": "retrieve-more",
    "conflicting": "report-conflict",
    "unanswerable": "abstain",
    "underspecified": "ask-clarification",
    "outdated": "retrieve-fresh-source",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = {row["id"]: row for row in json.loads((ROOT / args.benchmark).read_text(encoding="utf-8"))}
    results = json.loads((ROOT / args.results).read_text(encoding="utf-8"))
    output = []
    sample_objects = {
        sample.id: sample for sample in ROUND.load_benchmark(str(ROOT / args.benchmark))
    }
    for result in results:
        sid = result["sample_id"]
        sample = samples[sid]
        sample_object = sample_objects[sid]
        all_docs = {doc["doc_id"]: doc for doc in sample["initial_evidence"] + sample["evidence_pool"]}
        if sample.get("conflict_doc"):
            all_docs[sample["conflict_doc"]["doc_id"]] = sample["conflict_doc"]
        seen_ids = set()
        for round_data in result.get("rounds") or []:
            seen_ids.update(round_data.get("new_doc_ids") or [])
            state = ROUND._oracle_state(sample_object, seen_ids)
            visible_docs = [all_docs[doc_id] for doc_id in sorted(seen_ids) if doc_id in all_docs]
            if not visible_docs:
                continue
            round_idx = int(round_data.get("round_idx", 0))
            output.append(
                {
                    **sample,
                    "id": f"{sid}__r{round_idx}",
                    "gold_state": state,
                    "gold_action": STATE_TO_ACTION[state],
                    "initial_evidence": visible_docs,
                    "evidence_pool": visible_docs,
                    "supporting_doc_ids": [doc_id for doc_id in sample.get("supporting_doc_ids", []) if doc_id in seen_ids],
                    "perturbation_notes": f"round-aligned observation from {sid}, round {round_idx}",
                }
            )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    from collections import Counter

    print(f"wrote {len(output)} round observations -> {out_path}")
    print(dict(Counter(row["gold_state"] for row in output)))


if __name__ == "__main__":
    main()
