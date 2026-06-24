"""Build a paired recovery benchmark with a *noisy* evidence pool.

The clean recovery builder (`build_benchmark._build_{sufficient,missing}`) keeps
`evidence_pool` tiny — for a missing sample it is just
``init_docs + hidden_gold``. On such a pool a blind "always retrieve the whole
pool" baseline trivially recovers the hidden gold, so a *selective* controller
can never win: retrieval is effectively free and lossless.

This module keeps the gold / initial / hidden logic byte-for-byte identical
(it calls the same `_build_sufficient` / `_build_missing`) and only **augments
the pool with distractors**, so that blind retrieval pays a real recall cost:

  1. within-record hard negatives — the remaining HotpotQA TF-IDF distractor
     paragraphs the clean builder threw away (`non_idx[2:]`). These are the
     standard HotpotQA distractor setting, not synthetic noise.
  2. cross-record hard negatives — for each sample, the top-`n_cross`
     paragraphs (by BM25 against the question) drawn from *other* records'
     non-supporting paragraphs. A gold-answer string guard drops any candidate
     that would accidentally become valid evidence.

`initial_evidence`, `supporting_doc_ids` and `gold_*` are untouched, so the
round-0 observation and the recovery target are unchanged; only the pool a
retrieve-more action draws from gets harder.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from ..retrieval.bm25_retriever import BM25Index
from ..types import BenchmarkSample, EvidenceDoc
from .build_benchmark import _build_missing, _build_sufficient, _paragraph_to_doc
from .load_hotpotqa import (
    load_hotpotqa_samples,
    non_supporting_paragraph_indices,
    paragraph_text,
)


def _within_record_extra_distractors(
    record: dict, sid: str, skip_first: int = 2
) -> list[EvidenceDoc]:
    """Non-supporting paragraphs beyond the `skip_first` already used in init."""
    non_idx = non_supporting_paragraph_indices(record)
    return [_paragraph_to_doc(record, i, sid) for i in non_idx[skip_first:]]


def _build_global_candidates(records: list[dict]) -> list[tuple[str, str, str]]:
    """Flatten every record's non-supporting paragraphs into (qid, title, text)."""
    cands: list[tuple[str, str, str]] = []
    for r in records:
        for i in non_supporting_paragraph_indices(r):
            txt = paragraph_text(r, i)
            if txt:
                cands.append((r["_id"], r["context"]["title"][i], txt))
    return cands


def _pick_cross_distractors(
    global_cands: list[tuple[str, str, str]],
    exclude_qid: str,
    question: str,
    gold_answer: str,
    sid: str,
    n_cross: int,
) -> list[EvidenceDoc]:
    """Top-`n_cross` cross-record hard negatives by BM25 against the question."""
    if n_cross <= 0:
        return []
    pool = [
        EvidenceDoc(doc_id=f"c{i}", title=t, text=txt, source="cross_distractor",
                    freshness_score=0.5)
        for i, (qid, t, txt) in enumerate(global_cands)
        if qid != exclude_qid
    ]
    if not pool:
        return []
    index = BM25Index(pool)
    # Over-fetch so the gold-answer guard can drop a few without starving us.
    ranked = index.topk(question, k=n_cross * 3)
    gold_low = (gold_answer or "").strip().lower()
    out: list[EvidenceDoc] = []
    for d in ranked:
        if gold_low and gold_low in d.text.lower():
            continue  # would become valid evidence — keep benchmark honest
        out.append(d)
        if len(out) >= n_cross:
            break
    return [
        EvidenceDoc(doc_id=f"{sid}_xd{k}", title=d.title, text=d.text,
                    source="cross_distractor", freshness_score=0.5)
        for k, d in enumerate(out)
    ]


def _augment_pool(sample: BenchmarkSample, extra: list[EvidenceDoc]) -> BenchmarkSample:
    existing = {d.doc_id for d in sample.evidence_pool}
    add = [d for d in extra if d.doc_id not in existing]
    return dataclasses.replace(sample, evidence_pool=list(sample.evidence_pool) + add)


def build_distractor_pairs(
    n_pairs: int,
    seed: int,
    cache_dir: str,
    skip_qids: set[str],
    n_cross: int = 6,
) -> tuple[list[BenchmarkSample], int]:
    raw = load_hotpotqa_samples(n=n_pairs * 4 + len(skip_qids), seed=seed, cache_dir=cache_dir)
    global_cands = _build_global_candidates(raw)

    pairs: list[BenchmarkSample] = []
    pair_idx = 0
    for record in raw:
        if pair_idx >= n_pairs:
            break
        if record["_id"] in skip_qids:
            continue
        sid_suff = f"pair_{pair_idx:04d}_suff"
        sid_miss = f"pair_{pair_idx:04d}_miss"
        suff = _build_sufficient(record, sid_suff)
        miss = _build_missing(record, sid_miss)
        if suff is None or miss is None:
            continue

        suff = _augment_pool(
            suff,
            _within_record_extra_distractors(record, sid_suff)
            + _pick_cross_distractors(global_cands, record["_id"], suff.question,
                                      suff.gold_answer, sid_suff, n_cross),
        )
        miss = _augment_pool(
            miss,
            _within_record_extra_distractors(record, sid_miss)
            + _pick_cross_distractors(global_cands, record["_id"], miss.question,
                                      miss.gold_answer, sid_miss, n_cross),
        )
        pairs.append(suff)
        pairs.append(miss)
        pair_idx += 1
    return pairs, pair_idx
