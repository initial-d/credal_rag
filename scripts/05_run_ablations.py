"""Run ablation experiments: remove one component at a time and re-evaluate.

Full-version ablations cover both the MVP set and the new full-version components.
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


# Each ablation removes one component (or swaps the controller / loop).
# 'controller_override' and 'loop_override' apply at the config level instead of
# inside the orchestrator ablation dict.
ABLATIONS: dict[str, dict] = {
    # MVP set (still useful for comparison)
    "no_multiview": {"ablation": {"no_multiview": True}},
    "no_claim_graph": {"ablation": {"no_claim_graph": True}},
    "no_need_coverage": {"ablation": {"no_need_coverage": True}},
    "no_source_conflict": {"ablation": {"no_source_conflict": True}},
    "no_verifier": {"ablation": {"no_verifier": True}},
    # New full-version ablations
    "no_intent_ambiguity": {"ablation": {"no_intent_ambiguity": True}},
    "no_freshness": {"ablation": {"no_freshness": True}},
    "no_llm_coverage": {"ablation": {"no_llm_coverage": True}},
    "no_iterative_loop": {"ablation": {"no_iterative_loop": True}},
    "rule_vs_learned": {"ablation": {}, "controller_override": "learned"},
}


def _load_embedder(name: str):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name)
    except Exception:
        return None


def _load_learned_classifier(cfg: dict, backend: str = "logistic"):
    models_dir = Path(cfg.get("learned_classifier", {}).get("models_dir", "data/models"))
    path = models_dir / f"state_classifier_{backend}.pkl"
    if not path.exists():
        print(f"  [warn] learned classifier not found at {path}; using rule")
        return None
    clf = LearnedClassifier(backend=backend)
    clf.load(str(path))
    return clf


def run_ablation(
    name: str,
    spec: dict,
    samples,
    cfg: dict,
    config_path: str,
    out_dir: Path,
    workers: int,
):
    ablation = spec.get("ablation", {})
    controller_override = spec.get("controller_override")

    # Make a per-run config copy so overrides don't bleed across ablations
    run_cfg = json.loads(json.dumps(cfg))
    if controller_override:
        run_cfg.setdefault("controller", {})["type"] = controller_override

    client = make_client(cache_dir="data/cache/llm", config_path=config_path)
    embedder = _load_embedder(run_cfg["embedding"]["model"])

    learned_clf = None
    if run_cfg.get("controller", {}).get("type") == "learned":
        learned_clf = _load_learned_classifier(run_cfg)
        if learned_clf is None:
            run_cfg["controller"]["type"] = "rule"

    pipeline = OESCPipeline(
        client=client,
        config=run_cfg,
        embedder=embedder,
        ablation=ablation,
        learned_classifier=learned_clf,
    )

    out_path = out_dir / f"ablation_{name}.json"

    # Resume
    results: list[dict] = []
    done_ids: set = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
            done_ids = {r["sample_id"] for r in results}

    todo = [s for s in samples if s.id not in done_ids]
    if not todo:
        print(f"  [{name}] all {len(samples)} done")
        return

    write_lock = threading.Lock()
    counter = [len(results)]

    def run_one(sample):
        try:
            return pipeline.run(sample)
        except Exception as e:
            print(f"  [{name}] error {sample.id}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, s): s for s in todo}
        for future in as_completed(futures):
            res = future.result()
            if res is None:
                continue
            rd = res.to_dict()
            rd["method"] = f"ablation-{name}"
            with write_lock:
                results.append(rd)
                counter[0] += 1
                with out_path.open("w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                if counter[0] % 10 == 0 or counter[0] == len(samples):
                    print(f"  [{name}] {counter[0]}/{len(samples)}")

    print(f"  [{name}] Done: {len(results)} -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--out-dir", default="data/results")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated names of ablations to run (default: all)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = load_benchmark(args.benchmark)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        missing = [n for n in names if n not in ABLATIONS]
        if missing:
            raise SystemExit(f"Unknown ablations: {missing}. Choose from: {list(ABLATIONS)}")
        ablations = {n: ABLATIONS[n] for n in names}
    else:
        ablations = ABLATIONS

    for name, spec in ablations.items():
        print(f"Running ablation: {name}")
        run_ablation(name, spec, samples, cfg, args.config, out_dir, args.workers)

    print("\nAll ablations complete.")


if __name__ == "__main__":
    main()
