"""Run the three baselines over the full benchmark."""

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

from oesc_rag.baselines.self_consistency import run_self_consistency  # noqa: E402
from oesc_rag.baselines.vanilla_rag import run_vanilla  # noqa: E402
from oesc_rag.baselines.verifier_only import run_verifier_only  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import make_client  # noqa: E402


BASELINES = {
    "vanilla": run_vanilla,
    "self_consistency": run_self_consistency,
    "verifier_only": run_verifier_only,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--out-dir", default="data/results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=list(BASELINES.keys()),
        choices=list(BASELINES.keys()),
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = load_benchmark(args.benchmark)
    if args.limit:
        samples = samples[: args.limit]

    client = make_client(cache_dir="data/cache/llm", config_path=args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.baselines:
        fn = BASELINES[name]
        out_path = out_dir / f"{name}_results.json"

        # Resume support
        results: list[dict] = []
        done_ids: set = set()
        if out_path.exists():
            with out_path.open("r", encoding="utf-8") as f:
                results = json.load(f)
                done_ids = {r["sample_id"] for r in results}
            print(f"[{name}] resuming: {len(done_ids)} done")

        todo = [s for s in samples if s.id not in done_ids]
        if not todo:
            print(f"[{name}] all done ({len(samples)})")
            continue

        write_lock = threading.Lock()
        counter = [len(results)]

        def run_one(sample, _fn=fn):
            try:
                return _fn(client, sample, cfg)
            except Exception as e:
                print(f"[error] {name} on {sample.id}: {e}")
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
                    if counter[0] % 10 == 0 or counter[0] == len(samples):
                        print(f"[{name}] {counter[0]}/{len(samples)}")

        print(f"Saved {len(results)} {name} results -> {out_path}")


if __name__ == "__main__":
    main()
