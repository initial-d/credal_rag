"""Run the 4 strong baselines on the OpenEvidenceStateQA benchmark.

Usage:
  python scripts/run_strong_baselines.py \
      --config configs/full.yaml \
      --benchmark data/benchmark/samples_full.json \
      --out-dir data/results \
      --workers 40 \
      --baselines direct-llm verifier-heuristic agentic-rag llm-classifier

All 4 baselines share the same backbone LLM, evidence pool, BM25
top-k, 3-round budget, and 6-action output space as OESC-RAG, so
their results are directly comparable on ActionAcc / FAR / CSAR /
cost-adjusted utility.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from tqdm import tqdm

from oesc_rag.baselines.adaptive_rag import run_adaptive
from oesc_rag.baselines.agentic_rag import run_agentic
from oesc_rag.baselines.direct_llm import run_direct_llm
from oesc_rag.baselines.llm_classifier import run_llm_classifier
from oesc_rag.baselines.verifier_heuristic import run_verifier_heuristic
from oesc_rag.llm import LLMClient, LLMConfig
from oesc_rag.types import BenchmarkSample


BASELINES = {
    "direct-llm": run_direct_llm,
    "verifier-heuristic": run_verifier_heuristic,
    "agentic-rag": run_agentic,
    "llm-classifier": run_llm_classifier,
    "adaptive-rag": run_adaptive,
}


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_samples(path: str) -> list[BenchmarkSample]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        raw = raw["samples"]
    return [BenchmarkSample.from_dict(d) for d in raw]


def run_one(name, fn, client, sample, config):
    try:
        return fn(client=client, sample=sample, config=config).to_dict()
    except Exception as e:
        return {
            "sample_id": sample.id,
            "method": name,
            "error": f"{type(e).__name__}: {e}",
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--out-dir", default="data/results")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument(
        "--baselines",
        nargs="+",
        default=list(BASELINES.keys()),
        choices=list(BASELINES.keys()),
    )
    ap.add_argument("--limit", type=int, default=0,
                    help="Limit to N samples (0 = all).")
    ap.add_argument("--cache-dir", default="data/cache/llm")
    args = ap.parse_args()

    config = load_config(args.config)
    samples = load_samples(args.benchmark)
    if args.limit:
        samples = samples[: args.limit]
    print(f"Loaded {len(samples)} samples from {args.benchmark}")

    api_cfg = config.get("api", {})
    openai_cfg = config.get("openai", {})
    client = LLMClient(
        config=LLMConfig(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=api_cfg.get("base_url"),
            max_retries=int(openai_cfg.get("max_retries", 3)),
            timeout=int(openai_cfg.get("timeout", 60)),
        ),
        cache_dir=args.cache_dir,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.baselines:
        fn = BASELINES[name]
        results: list[dict] = []
        print(f"\n=== {name} | {len(samples)} samples | {args.workers} workers ===")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(run_one, name, fn, client, s, config)
                for s in samples
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=name):
                results.append(fut.result())

        # Sort by sample_id for stable diffs across runs
        results.sort(key=lambda r: r.get("sample_id", ""))

        out_path = out_dir / f"{name.replace('-', '_')}_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        n_errors = sum(1 for r in results if "error" in r)
        n_actions = {}
        for r in results:
            a = r.get("predicted_action", "?")
            n_actions[a] = n_actions.get(a, 0) + 1
        print(f"  Wrote {out_path}")
        print(f"  Errors: {n_errors}")
        print(f"  Action distribution: {n_actions}")


if __name__ == "__main__":
    main()
