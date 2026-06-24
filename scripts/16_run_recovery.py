"""Run the paired sufficient/missing recovery benchmark across 4 methods.

For each method we run the *same 80 instances* and write per-method results
under ``--out-dir/{method}_results.json``. The OESC and agentic baselines are
forced to use ``intervention.initial_only_observation=true`` so Round 0 sees
only ``initial_evidence``; the full ``evidence_pool`` is unlocked only after
the controller decides ``retrieve-more`` (or ``retrieve-fresh-source``).

Methods:
  vanilla         single-shot retrieval over initial_evidence + answer
  always_retrieve forced two-round: initial_evidence then evidence_pool
  oesc            OESC-RAG with honest Round 0
  agentic         agentic-RAG with honest Round 0

The companion script ``17_evaluate_recovery.py`` reads these files and reports
recovery_rate, no_harm_rate, hidden_evidence_recall_post_action, and
pairwise_control_accuracy.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from oesc_rag.baselines.agentic_rag import run_agentic  # noqa: E402
from oesc_rag.baselines.always_retrieve import run_always_retrieve  # noqa: E402
from oesc_rag.baselines.vanilla_rag import run_vanilla  # noqa: E402
from oesc_rag.controller.learned_classifier import LearnedClassifier  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import make_client  # noqa: E402
from oesc_rag.orchestrator import OESCPipeline  # noqa: E402


def _load_embedder(name: str):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name)
    except Exception as e:
        print(f"[warn] could not load sentence-transformer '{name}': {e}; using fallback")
        return None


def _load_learned(cfg: dict, backend: str):
    models_dir = Path(cfg.get("learned_classifier", {}).get("models_dir", "data/models"))
    path = models_dir / f"state_classifier_{backend}.pkl"
    if not path.exists():
        return None
    clf = LearnedClassifier(backend=backend)
    clf.load(str(path))
    return clf


def _run_method(
    name: str,
    samples: list,
    cfg: dict,
    client,
    embedder,
    learned_clf,
    out_path: Path,
    workers: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume
    results: list[dict] = []
    done_ids: set = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
            done_ids = {r["sample_id"] for r in results}
        print(f"[{name}] resuming: {len(done_ids)}/{len(samples)} done")

    todo = [s for s in samples if s.id not in done_ids]
    if not todo:
        print(f"[{name}] all {len(samples)} samples already done -> {out_path}")
        return

    if name == "oesc":
        pipeline = OESCPipeline(
            client=client, config=cfg, embedder=embedder, learned_classifier=learned_clf,
        )
        runner = lambda s: pipeline.run(s)
    elif name == "vanilla":
        runner = lambda s: run_vanilla(client, s, cfg)
    elif name == "always_retrieve":
        runner = lambda s: run_always_retrieve(client, s, cfg)
    elif name == "agentic":
        runner = lambda s: run_agentic(client, s, cfg)
    else:
        raise ValueError(f"unknown method: {name}")

    write_lock = threading.Lock()
    counter = [len(results)]

    def run_one(sample):
        try:
            return runner(sample)
        except Exception as e:
            print(f"[error] {name} on {sample.id}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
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
                if counter[0] % 5 == 0 or counter[0] == len(samples):
                    print(f"[{name}] {counter[0]}/{len(samples)}")

    print(f"[{name}] saved {len(results)} -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument(
        "--benchmark", default="data/benchmark/recovery_pairs_dev.json",
    )
    parser.add_argument("--out-dir", default="data/results/recovery_dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vanilla", "always_retrieve", "agentic", "oesc"],
        choices=["vanilla", "always_retrieve", "agentic", "oesc"],
    )
    parser.add_argument(
        "--learned-backend",
        choices=["logistic", "xgboost"],
        default="logistic",
    )
    parser.add_argument(
        "--no-intervention",
        action="store_true",
        help="Disable initial_only_observation (re-introduces Round 0 leak; for diagnosis only)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Force the intervention on for OESC/agentic unless --no-intervention.
    # vanilla/always_retrieve don't read this flag (they're explicit).
    cfg.setdefault("intervention", {})
    cfg["intervention"]["initial_only_observation"] = not args.no_intervention

    samples = load_benchmark(args.benchmark)
    if args.limit:
        samples = samples[: args.limit]
    print(f"Loaded {len(samples)} samples from {args.benchmark}")
    print(
        f"intervention.initial_only_observation = "
        f"{cfg['intervention']['initial_only_observation']}"
    )

    client = make_client(cache_dir="data/cache/llm", config_path=args.config)
    embedder = _load_embedder(cfg["embedding"]["model"]) if "oesc" in args.methods else None
    learned_clf = None
    if "oesc" in args.methods and cfg.get("controller", {}).get("type") == "learned":
        learned_clf = _load_learned(cfg, args.learned_backend)
        if learned_clf is None:
            cfg.setdefault("controller", {})["type"] = "rule"
            print("[warn] learned classifier not found; OESC will run with rule controller")

    out_dir = Path(args.out_dir)
    for method in args.methods:
        method_cfg = copy.deepcopy(cfg)  # avoid cross-method mutation
        out_path = out_dir / f"{method}_results.json"
        _run_method(
            name=method,
            samples=samples,
            cfg=method_cfg,
            client=client,
            embedder=embedder,
            learned_clf=learned_clf,
            out_path=out_path,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
