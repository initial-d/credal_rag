"""Run the OESC-RAG pipeline (full version) over the benchmark and save results.

Supports both the rule-based and the learned classifier via --controller.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from oesc_rag.controller.learned_classifier import LearnedClassifier  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import make_client  # noqa: E402
from oesc_rag.orchestrator import OESCPipeline  # noqa: E402


def _load_embedder(name: str):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name)
    except Exception as e:
        print(f"[warn] could not load sentence-transformer '{name}': {e}; using token-jaccard fallback")
        return None


def _load_learned_classifier(cfg: dict, backend: str) -> LearnedClassifier | None:
    models_dir = Path(cfg.get("learned_classifier", {}).get("models_dir", "data/models"))
    path = models_dir / f"state_classifier_{backend}.pkl"
    if not path.exists():
        print(f"[warn] learned classifier not found at {path}; falling back to rule")
        return None
    clf = LearnedClassifier(backend=backend)
    clf.load(str(path))
    print(f"[info] loaded learned classifier from {path}")
    return clf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--out", default="data/results/oesc_full_rule.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--controller",
        choices=["rule", "learned"],
        default=None,
        help="Override the controller.type in the config",
    )
    parser.add_argument(
        "--learned-backend",
        choices=["logistic", "xgboost"],
        default="logistic",
        help="Backend to load when --controller=learned",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.controller:
        cfg.setdefault("controller", {})["type"] = args.controller

    samples = load_benchmark(args.benchmark)
    if args.limit:
        samples = samples[: args.limit]

    client = make_client(cache_dir="data/cache/llm", config_path=args.config)
    embedder = _load_embedder(cfg["embedding"]["model"])

    learned_clf = None
    if cfg.get("controller", {}).get("type") == "learned":
        learned_clf = _load_learned_classifier(cfg, args.learned_backend)
        if learned_clf is None:
            cfg["controller"]["type"] = "rule"

    pipeline = OESCPipeline(
        client=client,
        config=cfg,
        embedder=embedder,
        learned_classifier=learned_clf,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    results: list[dict] = []
    done_ids: set = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
            done_ids = {r["sample_id"] for r in results}
        print(f"Resuming: {len(done_ids)} samples already done")

    todo = [s for s in samples if s.id not in done_ids]
    if not todo:
        print(f"All {len(samples)} samples already done.")
        return

    controller_type = cfg.get("controller", {}).get("type", "rule")
    print(f"Running {len(todo)} samples with {args.workers} workers (controller={controller_type})...")

    write_lock = threading.Lock()
    counter = [len(results)]

    def run_one(sample):
        try:
            return pipeline.run(sample)
        except Exception as e:
            print(f"[error] sample {sample.id}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, s): s for s in todo}
        for future in as_completed(futures):
            sample = futures[future]
            res = future.result()
            if res is None:
                continue
            with write_lock:
                results.append(res.to_dict())
                counter[0] += 1
                with out_path.open("w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                rounds_n = len(res.rounds)
                calls = int(res.cost.get("llm_calls", 0))
                print(
                    f"[{counter[0]}/{len(samples)}] {sample.id} -> "
                    f"{res.predicted_state} (rounds={rounds_n}, calls={calls})"
                )

    print(f"Done: {len(results)} OESC-RAG results -> {out_path}")


if __name__ == "__main__":
    main()
