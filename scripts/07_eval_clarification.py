"""LLM-as-judge evaluation of clarification quality on underspecified samples.

For each underspecified sample where the pipeline predicted ask-clarification, ask
the LLM judge to score the clarification on a 1-5 rubric:
  5 = Asks exactly the right disambiguating question with concrete options.
  4 = Captures the main missing criterion, options could be sharper.
  3 = Partially relevant question, weak options.
  2 = Generic clarification, loosely related.
  1 = Off-topic or unhelpful.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import make_client  # noqa: E402


JUDGE_PROMPT = """You are a clarification-quality judge.

A user asked an underspecified question; a RAG system produced a clarification \
question instead of answering. Score the clarification on a 1-5 rubric:
  5 = Asks exactly the right disambiguating question with concrete options.
  4 = Captures the main missing criterion; options could be sharper.
  3 = Partially relevant question, weak options.
  2 = Generic clarification, loosely related.
  1 = Off-topic or unhelpful.

Output JSON only:
{{
  "score": 1-5,
  "rationale": "one short sentence"
}}

Original (underspecified) question:
{question}

Latent criteria (hidden from the system):
{criteria}

System's clarification:
{clarification}

Options offered:
{options}
"""


def _load_results(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--results", default="data/results/oesc_full_rule.json")
    parser.add_argument("--out", default="data/results/clarification_judge.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    results = _load_results(args.results)
    client = make_client(cache_dir="data/cache/llm", config_path=args.config)
    judge_model = cfg["models"].get("clarification", "huaweicloud/deepseek-v3")

    underspecified = [
        r for r in results
        if r["sample_id"] in gold
        and gold[r["sample_id"]].gold_state == "underspecified"
    ]
    print(f"Found {len(underspecified)} underspecified samples in results")

    scored: list[dict] = []
    for r in underspecified:
        sample = gold[r["sample_id"]]
        clar = r.get("clarification")
        triggered = r.get("predicted_action") == "ask-clarification"

        if not triggered or not clar:
            scored.append({
                "sample_id": r["sample_id"],
                "triggered": triggered,
                "score": 0,
                "rationale": "No clarification produced",
            })
            continue

        criteria_text = ", ".join(sample.latent_criteria) if sample.latent_criteria else "(unknown)"
        options_text = ", ".join(clar.get("options") or []) or "(none)"

        prompt = JUDGE_PROMPT.format(
            question=sample.question,
            criteria=criteria_text,
            clarification=clar.get("text", ""),
            options=options_text,
        )
        try:
            data = client.chat_json(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            try:
                score = int(data.get("score", 0))
            except (TypeError, ValueError):
                score = 0
            score = max(0, min(5, score))
            rationale = str(data.get("rationale", "")).strip()
        except Exception as e:
            score = 0
            rationale = f"judge error: {e}"

        scored.append({
            "sample_id": r["sample_id"],
            "triggered": triggered,
            "score": score,
            "rationale": rationale,
            "clarification": clar.get("text", ""),
        })

    # Aggregate
    triggered_count = sum(1 for s in scored if s["triggered"])
    triggered_scored = [s for s in scored if s["triggered"] and s["score"] > 0]
    mean_score = (
        sum(s["score"] for s in triggered_scored) / len(triggered_scored)
        if triggered_scored
        else 0.0
    )
    high_quality = sum(1 for s in triggered_scored if s["score"] >= 4)
    high_quality_rate = high_quality / len(underspecified) if underspecified else 0.0

    summary = {
        "n_underspecified": len(underspecified),
        "n_triggered_clarification": triggered_count,
        "trigger_rate": triggered_count / len(underspecified) if underspecified else 0.0,
        "mean_score_of_triggered": mean_score,
        "high_quality_rate_overall": high_quality_rate,
        "scored": scored,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nUnderspecified samples:        {len(underspecified)}")
    print(f"Triggered ask-clarification:   {triggered_count}")
    print(f"Mean judge score (1-5):        {mean_score:.2f}")
    print(f"High-quality (>=4) rate:       {high_quality_rate:.1%}")
    print(f"\nFull report -> {out_path}")


if __name__ == "__main__":
    main()
