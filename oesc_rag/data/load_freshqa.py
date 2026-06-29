"""Build real-sourced OUTDATED samples from FreshQA.

FreshQA (Vu et al., 2023, "FreshLLMs") annotates questions by how fast their
answer changes over time: ``never-changing``, ``slow-changing``,
``fast-changing`` (plus a ``false_premise`` flag). Each record carries the
answer that was valid ``as of`` an ``effective_year`` and the human
``fact_type`` label.

This is an external, human-assigned temporal label -- the analogue of our
synthetic ``inject_outdated`` perturbation, but with the staleness sourced
rather than manufactured. We reuse it as a circularity check: on a *real*
time-sensitive question whose evidence carries a real, now-old effective date,
does \\oesc{} read the state as ``outdated`` and choose
``retrieve-fresh-source`` -- or does it answer from the stale evidence?

Selection: ``fast-changing`` / ``slow-changing`` records that are not
false-premise and have a non-empty primary answer. Evidence: a single chunk
stating that answer ``as of {effective_year}``; the *temporal staleness* (the
thing that defines the state) is external -- only the surface phrasing of the
chunk is templated, exactly as in the AmbigQA loader. We never invent an
answer or a date.

Two freshness encodings (see paper, external-validity section):
  * ``freshness_score=0.5`` (default) -- neutral; the deployed
    ``doc_freshness`` then *derives* freshness from the real ``timestamp``
    year. Same contract as the ConflictQA/AmbigQA loaders.
  * ``freshness_score=0.1`` -- encodes the known staleness implied by the real
    fast/slow-changing label, isolating the time-sensitivity detector.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Optional

from ..types import BenchmarkSample, EvidenceDoc

_CHANGING = ("fast-changing", "slow-changing")

# Our deployed reference year (matches freshness_scorer.doc_freshness default).
# Only records whose evidence is *strictly past* this year are genuinely stale
# and therefore legitimately labelled ``outdated``. FreshQA records effective in
# 2025/2026 are current-as-of-now and would be mislabelled as outdated.
_REFERENCE_YEAR = 2025


def _parse_eff_year(eff: str) -> Optional[int]:
    """Parse FreshQA ``effective_year`` into an int.

    Handles bare years (``"2022"``) and ``"before YYYY"`` (mapped to ``YYYY-1``,
    i.e. strictly before that year). Returns None if no 4-digit year is present.
    """
    s = eff.strip().lower()
    m = re.search(r"(19|20)\d{2}", s)
    if not m:
        return None
    year = int(m.group())
    if s.startswith("before"):
        year -= 1
    return year


def _load_raw(cache_dir: str = "data/raw") -> list[dict[str, Any]]:
    """Load the cached FreshQA export as plain dicts."""
    path = Path(cache_dir) / "freshqa.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _primary_answer(record: dict[str, Any]) -> str:
    """First non-empty answer_i."""
    for i in range(10):
        a = str(record.get(f"answer_{i}", "")).strip()
        if a:
            return a
    return ""


def _to_sample(
    record: dict[str, Any], idx: int, freshness_score: float
) -> Optional[BenchmarkSample]:
    q = str(record.get("question", "")).strip()
    fact_type = str(record.get("fact_type", "")).strip()
    false_premise = str(record.get("false_premise", "")).strip().upper() == "TRUE"
    eff_raw = str(record.get("effective_year", "")).strip()
    ans = _primary_answer(record)

    if false_premise or fact_type not in _CHANGING:
        return None
    if not (q and ans and eff_raw):
        return None

    eff_year = _parse_eff_year(eff_raw)
    # Keep only evidence that is *strictly past* our reference year -- a record
    # effective in 2025/2026 is current, not outdated, and must not carry the
    # ``outdated`` gold label.
    if eff_year is None or eff_year >= _REFERENCE_YEAR:
        return None
    eff = str(eff_year)

    sid = f"freshqa_{idx:04d}"
    doc = EvidenceDoc(
        doc_id=f"{sid}_0",
        title=f"Source (as of {eff})",
        text=f"{q} As of {eff}, the answer is {ans}.",
        source="freshqa",
        timestamp=eff,
        authority="neutral",
        authority_score=0.5,
        freshness_score=freshness_score,
    )

    return BenchmarkSample(
        id=sid,
        question=q,
        gold_state="outdated",
        gold_action="retrieve-fresh-source",
        gold_answer=ans,
        initial_evidence=[doc],
        evidence_pool=[doc],
        supporting_doc_ids=[doc.doc_id],
        source_qid=str(record.get("id", "")),
        perturbation_notes=(
            f"real FreshQA {fact_type}; single chunk states the answer as of "
            f"{eff!r} (real effective date); freshness_score={freshness_score}"
        ),
        time_sensitive=True,
    )


def build_freshqa_outdated(
    n: int = 40,
    seed: int = 42,
    cache_dir: str = "data/raw",
    freshness_score: float = 0.5,
) -> list[BenchmarkSample]:
    """Build up to n real-sourced outdated samples from FreshQA.

    ``freshness_score`` is stamped on every evidence chunk: 0.5 lets the
    pipeline derive freshness from the real timestamp; 0.1 encodes the known
    staleness from the fast/slow-changing label.
    """
    raw = _load_raw(cache_dir)
    rng = random.Random(seed)
    rng.shuffle(raw)

    out: list[BenchmarkSample] = []
    seen_q: set[str] = set()
    for record in raw:
        q = str(record.get("question", "")).strip().lower()
        if q in seen_q:
            continue
        sample = _to_sample(record, len(out), freshness_score)
        if sample is None:
            continue
        seen_q.add(q)
        out.append(sample)
        if len(out) >= n:
            break
    return out
