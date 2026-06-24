"""Recovery-experiment metrics for paired sufficient/missing benchmarks.

Compared to `metrics.py`, this module evaluates *what the action accomplished*
rather than *whether the action label matched*:

  - initial_f1 / final_f1: token-F1 of the system's round-0 answer vs the
                           answer it actually emitted at the end.
  - recovery_rate:         P(final correct | initial wrong) — the upside of
                           triggering retrieve-more.
  - no_harm_rate:          P(final F1 >= initial F1 | gold=sufficient) — the
                           downside of triggering retrieve-more when none was
                           needed.
  - hidden_evidence_recall_post_action: among missing samples, fraction whose
                           hidden supporting doc was retrieved in a round >= 1
                           (i.e. *after* the controller decided to retrieve).
  - pairwise_control_accuracy: among (sufficient, missing) pairs sharing a
                           source_qid, fraction where the controller routed
                           sufficient->answer AND missing->retrieve-more.
  - avg_llm_calls / avg_rounds: cost summary.

All methods read `result.metadata["initial_answer"]` to recover the round-0
answer. Vanilla and Always-Retrieve write this directly; OESC writes the
best-scoring round-0 candidate (see `orchestrator._pick_best_answer`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..types import BenchmarkSample, PipelineResult
from .metrics import _exact_match, _token_f1


# ------------------------------------------------------------------ helpers

def _initial_answer(result: PipelineResult) -> str | None:
    """Round-0 best answer if recorded in metadata; falls back to final."""
    md = result.metadata or {}
    init = md.get("initial_answer")
    if init is not None:
        return init
    return result.final_answer


def _hidden_supporting_ids(sample: BenchmarkSample) -> set[str]:
    init_ids = {d.doc_id for d in sample.initial_evidence}
    return {sid for sid in sample.supporting_doc_ids if sid not in init_ids}


def _post_action_doc_ids(result: PipelineResult) -> set[str]:
    """Doc IDs retrieved in any round with round_idx >= 1.

    Round 0 is the controller's observation; only retrievals on subsequent
    rounds are the consequence of an action (retrieve-more / retrieve-fresh).
    """
    out: set[str] = set()
    for rnd in result.rounds:
        if rnd.round_idx >= 1:
            out.update(rnd.new_doc_ids)
    return out


# ------------------------------------------------------------------ per-sample

def initial_final_f1(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
) -> dict[str, dict[str, float]]:
    """Per-state {initial_em, initial_f1, final_em, final_f1, n} averages."""
    by_state: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in results:
        sample = gold.get(r.sample_id)
        if sample is None:
            continue
        init_a = _initial_answer(r)
        final_a = r.final_answer
        rec = (
            float(_exact_match(init_a, sample.gold_answer)),
            _token_f1(init_a, sample.gold_answer),
            float(_exact_match(final_a, sample.gold_answer)),
            _token_f1(final_a, sample.gold_answer),
        )
        by_state[sample.gold_state].append(rec)
        by_state["__all__"].append(rec)

    out: dict[str, dict[str, float]] = {}
    for s, rows in by_state.items():
        if not rows:
            continue
        n = len(rows)
        out[s] = {
            "n": n,
            "initial_em": sum(r[0] for r in rows) / n,
            "initial_f1": sum(r[1] for r in rows) / n,
            "final_em": sum(r[2] for r in rows) / n,
            "final_f1": sum(r[3] for r in rows) / n,
        }
    return out


# ------------------------------------------------------------------ recovery

def recovery_rate(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
    initial_wrong_threshold: float = 0.5,
    final_correct_threshold: float = 0.5,
) -> dict[str, float]:
    """P(final correct | initial wrong).

    Reports both EM-strict and F1-thresholded variants. Restricted to the
    missing state by default (recovery only makes sense when there's something
    to recover).
    """
    em_wrong = em_recover = 0
    f1_wrong = f1_recover = 0
    for r in results:
        sample = gold.get(r.sample_id)
        if sample is None or sample.gold_state != "missing":
            continue
        init_a = _initial_answer(r)
        final_a = r.final_answer
        # EM strict
        if not _exact_match(init_a, sample.gold_answer):
            em_wrong += 1
            if _exact_match(final_a, sample.gold_answer):
                em_recover += 1
        # F1 thresholded
        if _token_f1(init_a, sample.gold_answer) < initial_wrong_threshold:
            f1_wrong += 1
            if _token_f1(final_a, sample.gold_answer) >= final_correct_threshold:
                f1_recover += 1
    return {
        "recovery_em": em_recover / em_wrong if em_wrong else 0.0,
        "recovery_f1": f1_recover / f1_wrong if f1_wrong else 0.0,
        "n_initial_wrong_em": em_wrong,
        "n_initial_wrong_f1": f1_wrong,
    }


def no_harm_rate(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
    tolerance: float = 0.0,
) -> dict[str, float]:
    """Among sufficient samples, fraction where final F1 >= initial F1 - tolerance.

    Failure mode this catches: retrieving the full pool surfaces a confusing
    distractor that flips a previously-correct answer to wrong.
    """
    suff = [
        r for r in results
        if gold.get(r.sample_id) is not None
        and gold[r.sample_id].gold_state == "sufficient"
    ]
    if not suff:
        return {"no_harm_f1": 0.0, "no_harm_em": 0.0, "n": 0}
    f1_ok = em_ok = 0
    for r in suff:
        sample = gold[r.sample_id]
        init_a = _initial_answer(r)
        final_a = r.final_answer
        init_f1 = _token_f1(init_a, sample.gold_answer)
        final_f1 = _token_f1(final_a, sample.gold_answer)
        if final_f1 >= init_f1 - tolerance:
            f1_ok += 1
        init_em = _exact_match(init_a, sample.gold_answer)
        final_em = _exact_match(final_a, sample.gold_answer)
        if (not init_em) or final_em:  # not init_em -> trivially ok; else require final_em
            em_ok += 1
    return {
        "no_harm_f1": f1_ok / len(suff),
        "no_harm_em": em_ok / len(suff),
        "n": len(suff),
    }


# ------------------------------------------------------------------ retrieval

def hidden_evidence_recall_post_action(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
) -> dict[str, float]:
    """Among missing samples, fraction whose hidden supporting doc was retrieved
    in a round_idx >= 1 step (i.e. a consequence of the controller's action).

    Splits out:
      - recall: hidden_supp ∩ post_action_retrieved is non-empty
      - precision: |hidden_supp ∩ post_action| / |post_action| (low when the
                   method retrieves a lot of unrelated docs to recover one).
    """
    miss = [
        r for r in results
        if gold.get(r.sample_id) is not None
        and gold[r.sample_id].gold_state == "missing"
    ]
    if not miss:
        return {"hidden_recall_post": 0.0, "post_retrieval_precision": 0.0, "n": 0}
    rec_hits = 0
    prec_sum = 0.0
    prec_n = 0
    for r in miss:
        sample = gold[r.sample_id]
        hidden = _hidden_supporting_ids(sample)
        if not hidden:
            rec_hits += 1
            continue
        post = _post_action_doc_ids(r)
        if hidden & post:
            rec_hits += 1
        if post:
            prec_sum += len(hidden & post) / len(post)
            prec_n += 1
    return {
        "hidden_recall_post": rec_hits / len(miss),
        "post_retrieval_precision": prec_sum / prec_n if prec_n else 0.0,
        "n": len(miss),
    }


# ------------------------------------------------------------------ control

def _round0_action(result: PipelineResult) -> str:
    """First-round action if recorded; else falls back to predicted_action.

    For iterative controllers (OESC, agentic), the FIRST action is the
    interesting control decision: did the controller choose to retrieve, or
    did it answer/abstain on the initial observation? `predicted_action` is
    the last action and reflects what happens AFTER retrieve-more unlocks the
    pool, so it always looks like 'answer' on a recovered sample.
    """
    if result.rounds:
        return result.rounds[0].action or result.predicted_action
    return result.predicted_action


def pairwise_control_accuracy(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
) -> dict[str, float]:
    """Group samples by source_qid; among pairs with both halves, fraction
    where controller routed sufficient->answer AND missing->retrieve-more.

    Two views:
      - *_final: based on result.predicted_action (the last action). Single-shot
                 methods (vanilla / always_retrieve) report this faithfully.
      - *_first: based on rounds[0].action (the round-0 decision). For OESC and
                 agentic, this is what the controller chose BEFORE the retrieval
                 loop, which is the design-level control quality.
    """
    by_qid: dict[str, dict[str, PipelineResult]] = defaultdict(dict)
    for r in results:
        sample = gold.get(r.sample_id)
        if sample is None or not sample.source_qid:
            continue
        by_qid[sample.source_qid][sample.gold_state] = r
    pairs = [
        (suff, miss) for d in by_qid.values()
        if "sufficient" in d and "missing" in d
        for suff, miss in [(d["sufficient"], d["missing"])]
    ]
    if not pairs:
        return {
            "pairwise_control_acc": 0.0, "n_pairs": 0,
            "suff_to_answer": 0.0, "miss_to_retrieve": 0.0,
            "pairwise_control_acc_first": 0.0,
            "suff_to_answer_first": 0.0, "miss_to_retrieve_first": 0.0,
        }

    both_final = both_first = 0
    suff_final = miss_final = 0
    suff_first = miss_first = 0
    for suff, miss in pairs:
        s_f = suff.predicted_action == "answer"
        m_f = miss.predicted_action == "retrieve-more"
        s_r = _round0_action(suff) == "answer"
        m_r = _round0_action(miss) == "retrieve-more"
        if s_f: suff_final += 1
        if m_f: miss_final += 1
        if s_f and m_f: both_final += 1
        if s_r: suff_first += 1
        if m_r: miss_first += 1
        if s_r and m_r: both_first += 1
    return {
        "pairwise_control_acc": both_final / len(pairs),
        "suff_to_answer": suff_final / len(pairs),
        "miss_to_retrieve": miss_final / len(pairs),
        "pairwise_control_acc_first": both_first / len(pairs),
        "suff_to_answer_first": suff_first / len(pairs),
        "miss_to_retrieve_first": miss_first / len(pairs),
        "n_pairs": len(pairs),
    }


# ------------------------------------------------------------------ cost

def avg_cost(results: list[PipelineResult]) -> dict[str, float]:
    if not results:
        return {"avg_llm_calls": 0.0, "avg_rounds": 0.0, "n": 0}
    calls = [r.cost.get("llm_calls", 0.0) for r in results]
    rnds = [r.cost.get("rounds", 0.0) for r in results]
    return {
        "avg_llm_calls": sum(calls) / len(calls),
        "avg_rounds": sum(rnds) / len(rnds),
        "n": len(results),
    }


# ------------------------------------------------------------------ summary

def summarize_recovery(
    results: list[PipelineResult],
    gold: dict[str, BenchmarkSample],
) -> dict[str, Any]:
    return {
        "n": len(results),
        "answer_quality": initial_final_f1(results, gold),
        "recovery": recovery_rate(results, gold),
        "no_harm": no_harm_rate(results, gold),
        "hidden_evidence": hidden_evidence_recall_post_action(results, gold),
        "control": pairwise_control_accuracy(results, gold),
        "cost": avg_cost(results),
    }
