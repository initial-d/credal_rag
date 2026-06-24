"""Build the OpenEvidenceStateQA benchmark and save to disk.

For the full version: 240 samples (40 per state) across 6 states.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from oesc_rag.data.build_benchmark import (  # noqa: E402
    DEFAULT_STATES,
    build_benchmark,
    save_benchmark,
)
from oesc_rag.llm import make_client  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--out", default="data/benchmark/samples_full.json")
    parser.add_argument("--per-state", type=int, default=None)
    parser.add_argument("--n-source", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    per_state = args.per_state or cfg["data"]["num_samples_per_state"]
    states = tuple(cfg["data"].get("states", DEFAULT_STATES))
    client = make_client(cache_dir="data/cache/llm", config_path=args.config)

    samples = build_benchmark(
        n_source=args.n_source,
        per_state=per_state,
        seed=args.seed,
        cache_dir=cfg["data"]["raw_dir"],
        client=client,
        models=cfg["models"],
        states=states,
    )

    save_benchmark(samples, args.out)

    counts: dict[str, int] = {}
    for s in samples:
        counts[s.gold_state] = counts.get(s.gold_state, 0) + 1
    print(f"Built {len(samples)} samples -> {args.out}")
    for state, n in sorted(counts.items()):
        print(f"  {state}: {n}")


if __name__ == "__main__":
    main()
