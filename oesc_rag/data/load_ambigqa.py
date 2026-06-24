"""Build real-sourced UNDERSPECIFIED samples from AmbigQA.

AmbigQA (Min et al., 2020) annotates Natural-Questions queries that are
*genuinely* ambiguous: each ``multipleQAs`` record carries human-written
disambiguated (question, answer) pairs, one per latent interpretation.

This is an external, human-assigned ambiguity label -- the opposite of our
synthetic ``inject_underspecified`` rewrite. We reuse it as a circularity
check: does \oesc{}'s intent-ambiguity feature fire on *real* ambiguous
questions, and is the state read as ``underspecified`` (multiple defensible
answers under different criteria) rather than ``conflicting`` (contradictory
claims)?

Evidence construction: one chunk per disambiguated interpretation, stating the
human-annotated answer for that interpretation. The *multiplicity* (the thing
that defines the state) is external; only the surface phrasing of each chunk is
templated. We never invent an answer.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

from ..types import BenchmarkSample, EvidenceDoc


def _load_raw(cache_dir: str = "data/raw") -> list[dict[str, Any]]:
    """Load + cache the AmbigQA light validation split as plain dicts."""
    cache_path = Path(cache_dir) / "ambigqa_light_validation.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset

    ds = load_dataset("ambig_qa", "light", split="validation")
    raw = [
        {"id": r["id"], "question": r["question"], "annotations": r["annotations"]}
        for r in ds
    ]
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    return raw


def _best_interpretations(
    annotations: dict[str, Any],
) -> list[tuple[str, str]]:
    """Return [(disambiguated_question, canonical_answer)] for the richest annotator.

    Picks the annotator entry with the most disambiguated pairs, then keeps only
    pairs with a distinct canonical answer (first alias). Returns [] if the record
    does not yield >=2 distinct-answer interpretations.
    """
    types = annotations.get("type") or []
    if "multipleQAs" not in types:
        return []
    qa_pairs = annotations.get("qaPairs") or []

    best: list[tuple[str, str]] = []
    for entry in qa_pairs:
        questions = entry.get("question") or []
        answers = entry.get("answer") or []
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for dq, aliases in zip(questions, answers):
            dq = str(dq).strip()
            if not dq or not aliases:
                continue
            canonical = str(aliases[0]).strip()
            if not canonical or canonical.lower() in seen:
                continue
            seen.add(canonical.lower())
            pairs.append((dq, canonical))
        if len(pairs) > len(best):
            best = pairs
    return best if len(best) >= 2 else []


def _to_sample(
    record: dict[str, Any], idx: int
) -> Optional[BenchmarkSample]:
    interps = _best_interpretations(record["annotations"])
    if not interps:
        return None

    sid = f"undeamb_{idx:04d}"
    docs: list[EvidenceDoc] = []
    criteria: list[str] = []
    answers: list[str] = []
    for i, (dq, ans) in enumerate(interps):
        docs.append(
            EvidenceDoc(
                doc_id=f"{sid}_{i}",
                title=f"Interpretation {i + 1}",
                text=f"{dq} The answer is {ans}.",
                source="ambigqa",
                freshness_score=0.5,
            )
        )
        criteria.append(dq)
        answers.append(ans)

    return BenchmarkSample(
        id=sid,
        question=record["question"],
        gold_state="underspecified",
        gold_action="ask-clarification",
        gold_answer="; ".join(answers),
        initial_evidence=docs,
        evidence_pool=list(docs),
        supporting_doc_ids=[d.doc_id for d in docs],
        source_qid=str(record["id"]),
        perturbation_notes=(
            "real AmbigQA multipleQAs; evidence = one chunk per "
            "human-disambiguated interpretation"
        ),
        latent_criteria=criteria,
    )


def build_ambigqa_underspecified(
    n: int = 40,
    seed: int = 42,
    cache_dir: str = "data/raw",
) -> list[BenchmarkSample]:
    """Build up to n real-sourced underspecified samples from AmbigQA."""
    raw = _load_raw(cache_dir)
    rng = random.Random(seed)
    rng.shuffle(raw)

    out: list[BenchmarkSample] = []
    for record in raw:
        sample = _to_sample(record, len(out))
        if sample is None:
            continue
        out.append(sample)
        if len(out) >= n:
            break
    return out
