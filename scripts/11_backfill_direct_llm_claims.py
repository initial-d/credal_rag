"""Backfill claims extraction + verification onto Direct-LLM results.

The Direct-LLM baseline was originally stored with empty `claims` and
`verifications` (it's a single-call answer-only baseline), which made its
UCR=0 by construction -- an artifact that distorts the Utility / Pareto
narrative in the evaluation report.

This script:
  1. Loads direct_llm_results.json + benchmark.
  2. For each sample whose `final_answer` is a non-empty string,
     extracts atomic claims via `extract_claims()`.
  3. Verifies those claims against the sample's `initial_evidence`
     (the same evidence Direct-LLM had access to at answer time).
  4. Writes the new claims into `candidate_answers[0].claims`
     and the verifications into `verifications`.
  5. Saves to a new JSON file so the original is preserved.

Run:
  python scripts/11_backfill_direct_llm_claims.py \
      --results data/results/direct_llm_results.json \
      --benchmark data/benchmark/samples_full.json \
      --config configs/full.yaml \
      --out data/results/direct_llm_results_backfilled.json \
      --workers 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import LLMClient, LLMConfig  # noqa: E402
from oesc_rag.pipeline.claim_extractor import extract_claims  # noqa: E402
from oesc_rag.pipeline.claim_verifier import verify_claims  # noqa: E402


def _backfill_one(
    record: dict,
    sample,
    client: LLMClient,
    extract_model: str,
    verify_model: str,
) -> dict:
    """Mutate `record` in place: fill in claims + verifications."""
    final = record.get("final_answer")
    if not final or not isinstance(final, str) or not final.strip():
        return record

    # Extract claims from the LLM's actual response
    claims = extract_claims(
        client=client,
        answer_text=final,
        question=sample.question,
        source_answer_idx=0,
        model=extract_model,
        max_claims=8,
    )
    if not claims:
        # Make sure candidate_answers[0].claims is at least an empty list
        if not record.get("candidate_answers"):
            record["candidate_answers"] = [
                {
                    "answer_text": final,
                    "claims": [],
                    "confidence": 0.5,
                    "evidence_view_idx": 0,
                    "missing_info": None,
                }
            ]
        else:
            record["candidate_answers"][0]["answer_text"] = final
            record["candidate_answers"][0]["claims"] = []
        record["verifications"] = []
        return record

    # Verify against initial evidence (what Direct-LLM had at answer time)
    verifs = verify_claims(
        client=client,
        claims=claims,
        evidence=sample.initial_evidence,
        model=verify_model,
        max_docs=10,
    )

    # Write back
    if not record.get("candidate_answers"):
        record["candidate_answers"] = [
            {
                "answer_text": final,
                "claims": [c.to_dict() for c in claims],
                "confidence": 0.5,
                "evidence_view_idx": 0,
                "missing_info": None,
            }
        ]
    else:
        record["candidate_answers"][0]["answer_text"] = final
        record["candidate_answers"][0]["claims"] = [c.to_dict() for c in claims]
    record["verifications"] = [v.to_dict() for v in verifs]
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results/direct_llm_results.json")
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--out", default="data/results/direct_llm_results_backfilled.json")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    api = cfg.get("api", {})
    models = cfg.get("models", {})
    extract_model = models.get("claim_extractor", "default-chat-model")
    verify_model = models.get("claim_verifier", "default-chat-model")

    client = LLMClient(
        config=LLMConfig(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=api.get("base_url"),
            max_retries=cfg.get("openai", {}).get("max_retries", 3),
            timeout=cfg.get("openai", {}).get("timeout", 60),
        ),
        cache_dir="data/cache/llm",
    )

    with open(args.results, "r", encoding="utf-8") as f:
        records = json.load(f)

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    # Skip records that already have claims (idempotent)
    todo = []
    for r in records:
        if r.get("sample_id") not in gold:
            continue
        existing = r.get("candidate_answers") or [{}]
        already = existing[0].get("claims") if existing else None
        if already:
            continue
        if not r.get("final_answer"):
            continue
        todo.append(r)

    print(f"Backfilling {len(todo)} / {len(records)} Direct-LLM records "
          f"(skipping ones with empty final_answer or pre-existing claims).")

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(
                _backfill_one,
                r,
                gold[r["sample_id"]],
                client,
                extract_model,
                verify_model,
            ): r
            for r in todo
        }
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] sample {futures[fut].get('sample_id')}: {e}")
            done += 1
            if done % 20 == 0:
                print(f"  ...{done}/{len(todo)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    # Quick UCR sanity check
    total = 0
    unsup = 0
    n_with_claims = 0
    for r in records:
        cas = r.get("candidate_answers") or []
        if not cas:
            continue
        claims = cas[0].get("claims") or []
        if claims:
            n_with_claims += 1
        sup_ids = {
            v["claim_id"] for v in r.get("verifications", [])
            if v.get("relation") == "support"
        }
        for c in claims:
            total += 1
            if c["claim_id"] not in sup_ids:
                unsup += 1

    print(f"\nSamples with non-empty claims: {n_with_claims}")
    print(f"Total claims: {total}")
    print(f"Unsupported claims: {unsup}")
    if total:
        print(f"Direct-LLM UCR (sanity): {unsup / total:.3f}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
