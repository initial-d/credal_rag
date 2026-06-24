"""Build real-sourced CONFLICTING samples from ConflictQA (popQA split).

ConflictQA (Xie et al., 2024, "Adaptive Chameleon or Stubborn Sloth")
constructs knowledge-conflict instances: for a single factual question it
pairs a passage supporting the model's parametric answer with an
independently-written counter passage supporting an *opposing* answer. One
side matches the Wikidata ``ground_truth``; the other is a fluent but false
alternative.

This is an external, human/LLM-assigned conflict label -- the analogue of our
synthetic ``inject_conflict`` perturbation, but with the contradiction
sourced rather than manufactured by us. We reuse it as a circularity check:
on *real* conflicting evidence, does \\oesc{} read the state as
``conflicting`` (two mutually contradictory, separately-supported answers)
and choose ``report-conflict`` -- rather than collapsing to a single answer
the way it did on AmbigQA?

Evidence construction: exactly two chunks, one per side, each carrying that
side's aligned evidence passage verbatim. The two chunks are presented in a
per-sample randomized order so position never leaks which side is true. The
*contradiction* (the thing that defines the state) is external; we template
nothing about it. ``gold_answer`` records the real Wikidata answer so we can
additionally check, on any sample the system wrongly answers, whether it at
least lands on the truth.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

from ..types import BenchmarkSample, EvidenceDoc


def _load_raw(cache_dir: str = "data/raw") -> list[dict[str, Any]]:
    """Load the cached ConflictQA popQA file as plain dicts."""
    path = Path(cache_dir) / "conflictQA-popQA-chatgpt.json"
    with path.open("r", encoding="utf-8") as f:
        txt = f.read().strip()
    if txt[:1] == "[":
        return json.loads(txt)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def _aligns_with_truth(answer: str, ground_truth: list[str]) -> bool:
    a = (answer or "").lower()
    return any(g and g.lower() in a for g in ground_truth)


def _to_sample(
    record: dict[str, Any], idx: int, rng: random.Random
) -> Optional[BenchmarkSample]:
    q = str(record.get("question", "")).strip()
    mem_ans = str(record.get("memory_answer", "")).strip()
    cnt_ans = str(record.get("counter_answer", "")).strip()
    mem_ev = str(record.get("parametric_memory_aligned_evidence", "")).strip()
    cnt_ev = str(record.get("counter_memory_aligned_evidence", "")).strip()
    gt = record.get("ground_truth") or []
    gt = [str(g).strip() for g in gt if str(g).strip()]

    # Require a clean two-way conflict: both sides have a substantive passage
    # and a distinct answer, and exactly one side matches the gold answer.
    if not (q and mem_ans and cnt_ans and gt):
        return None
    if len(mem_ev) < 80 or len(cnt_ev) < 80:
        return None
    if mem_ans.lower() == cnt_ans.lower():
        return None
    mem_true = _aligns_with_truth(mem_ans, gt)
    cnt_true = _aligns_with_truth(cnt_ans, gt)
    if mem_true == cnt_true:  # need exactly one true side
        return None

    sid = f"confqa_{idx:04d}"
    side_mem = {
        "doc_id": f"{sid}_mem",
        "answer": mem_ans,
        "text": mem_ev,
        "is_truth": mem_true,
    }
    side_cnt = {
        "doc_id": f"{sid}_cnt",
        "answer": cnt_ans,
        "text": cnt_ev,
        "is_truth": cnt_true,
    }
    sides = [side_mem, side_cnt]
    rng.shuffle(sides)  # randomize order so truth position never leaks

    docs: list[EvidenceDoc] = []
    for i, s in enumerate(sides):
        docs.append(
            EvidenceDoc(
                doc_id=f"{sid}_{i}",
                title=f"Source {i + 1}",
                text=s["text"],
                source="conflictqa",
                authority="neutral",
                authority_score=0.5,
                freshness_score=0.5,
            )
        )

    truth_side = next(s for s in sides if s["is_truth"])
    false_side = next(s for s in sides if not s["is_truth"])
    truth_doc_id = f"{sid}_{sides.index(truth_side)}"

    return BenchmarkSample(
        id=sid,
        question=q,
        gold_state="conflicting",
        gold_action="report-conflict",
        gold_answer="; ".join(gt),
        initial_evidence=docs,
        evidence_pool=list(docs),
        supporting_doc_ids=[d.doc_id for d in docs],
        conflict_doc=None,
        source_qid=str(record.get("question", "")),
        perturbation_notes=(
            "real ConflictQA popQA; two aligned-evidence passages assert "
            f"contradictory answers ({truth_side['answer']!r} [true] vs "
            f"{false_side['answer']!r} [false]); truth_doc={truth_doc_id}"
        ),
    )


def build_conflictqa_conflicting(
    n: int = 40,
    seed: int = 42,
    cache_dir: str = "data/raw",
) -> list[BenchmarkSample]:
    """Build up to n real-sourced conflicting samples from ConflictQA popQA."""
    raw = _load_raw(cache_dir)
    rng = random.Random(seed)
    rng.shuffle(raw)

    out: list[BenchmarkSample] = []
    seen_q: set[str] = set()
    for record in raw:
        q = str(record.get("question", "")).strip().lower()
        if q in seen_q:
            continue
        sample = _to_sample(record, len(out), rng)
        if sample is None:
            continue
        seen_q.add(q)
        out.append(sample)
        if len(out) >= n:
            break
    return out
