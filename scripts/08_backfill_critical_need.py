"""Backfill the 9th feature `critical_need_recall` into existing result files.

For each sample we use the benchmark's `initial_evidence` (the evidence
available BEFORE iterative retrieval) and ask a strict auditor LLM whether
each *essential* information need is DIRECTLY addressed by any single chunk.
The fraction of essential needs directly addressed becomes
`critical_need_recall`.

Using initial_evidence matches gold state semantics: MISSING = evidence
insufficient at initial state, before iterative retrieval recovers docs.

This avoids a full pipeline re-run: adding a defaulted field to StateFeatures
keeps every legacy JSON readable, and this script only makes one LLM call per
sample to populate the new dimension.

Usage:
    PYTHONUTF8=1 python scripts/08_backfill_critical_need.py \
        --results data/results/oesc_full_rule.json \
        --benchmark data/benchmark/samples_full.json \
        --config configs/full.yaml \
        --model huaweicloud/deepseek-v3 \
        --workers 30
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import make_client  # noqa: E402
from oesc_rag.pipeline.feature_extractor import _critical_need_recall_llm  # noqa: E402
from oesc_rag.types import EvidenceDoc, InformationNeed  # noqa: E402


def _load_results(path: Path) -> list[dict]:
    with path.open("rb") as f:
        return json.loads(f.read().decode("utf-8", "replace"))


def _doc_map(sample) -> dict[str, EvidenceDoc]:
    docs: dict[str, EvidenceDoc] = {}
    for e in sample.initial_evidence:
        docs[e.doc_id] = e
    for e in sample.evidence_pool:
        docs[e.doc_id] = e
    if sample.conflict_doc is not None:
        docs[sample.conflict_doc.doc_id] = sample.conflict_doc
    return docs


def _used_doc_ids(result: dict) -> list[str]:
    """Faithful set of evidence the pipeline saw, in first-seen order."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add(did: str) -> None:
        if did and did not in seen:
            seen.add(did)
            ordered.append(did)

    for rnd in result.get("rounds", []):
        for did in rnd.get("new_doc_ids", []) or []:
            add(did)
    if not ordered:
        for v in result.get("verifications", []):
            add(v.get("evidence_doc_id"))
    return ordered


def _initial_doc_ids(result: dict) -> list[str]:
    """Only first-round doc_ids, matching the initial evidence state."""
    rounds = result.get("rounds", [])
    if rounds:
        return list(rounds[0].get("new_doc_ids", []) or [])
    return _used_doc_ids(result)


def _essential_needs(result: dict) -> list[InformationNeed]:
    needs = []
    for n in result.get("information_needs", []):
        needs.append(
            InformationNeed(
                need_id=n.get("need_id", ""),
                description=n.get("description", ""),
                need_type=n.get("need_type", "entity"),
                is_essential=bool(n.get("is_essential", True)),
                suggested_query=n.get("suggested_query"),
            )
        )
    return needs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--model", default="huaweicloud/deepseek-v3")
    parser.add_argument("--out", default=None, help="defaults to --results (in place)")
    parser.add_argument("--workers", type=int, default=30)
    args = parser.parse_args()

    results = _load_results(Path(args.results))
    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    client = make_client(config_path=args.config)
    print(f"Loaded {len(results)} results, {len(gold)} benchmark samples")

    def work(idx_result: tuple[int, dict]) -> tuple[int, float]:
        idx, r = idx_result
        sid = r.get("sample_id")
        sample = gold.get(sid)
        if sample is None:
            return idx, 1.0
        needs = _essential_needs(r)
        # Use initial_evidence from the benchmark (not pipeline-retrieved docs)
        # to match gold state semantics: MISSING = evidence insufficient at
        # initial state, before iterative retrieval recovers missing docs.
        docs = list(sample.initial_evidence)
        if not docs:
            doc_map = _doc_map(sample)
            used_ids = _initial_doc_ids(r)
            docs = [doc_map[d] for d in used_ids if d in doc_map]
        try:
            val = _critical_need_recall_llm(
                question=sample.question,
                needs=needs,
                evidence_docs=docs,
                client=client,
                model=args.model,
            )
        except Exception as exc:  # fail open
            print(f"  [{sid}] error: {exc}")
            val = 1.0
        return idx, val

    values: dict[int, float] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(work, (i, r)) for i, r in enumerate(results)]
        done = 0
        for fut in as_completed(futures):
            idx, val = fut.result()
            values[idx] = val
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(results)} ...")

    for idx, val in values.items():
        results[idx].setdefault("features", {})["critical_need_recall"] = val

    out = Path(args.out) if args.out else Path(args.results)
    with out.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # quick distribution summary by gold state
    from collections import defaultdict
    by_state: dict[str, list[float]] = defaultdict(list)
    for r in results:
        s = gold.get(r.get("sample_id"))
        if s is not None:
            by_state[s.gold_state].append(
                r["features"].get("critical_need_recall", 1.0)
            )
    print(f"\nWrote {out}")
    print("critical_need_recall mean by gold state:")
    for st in sorted(by_state):
        vals = by_state[st]
        print(f"  {st:16s} n={len(vals):3d}  mean={sum(vals)/len(vals):.3f}")


if __name__ == "__main__":
    main()
