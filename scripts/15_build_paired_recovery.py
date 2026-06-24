"""Build paired recovery benchmark: same HotpotQA question, two versions.

For each source HotpotQA record we emit:
  - a `sufficient` sample (all supporting paragraphs kept in initial_evidence)
  - a `missing`    sample (one supporting paragraph hidden, available only in the
                           larger evidence_pool)

Both share the same `source_qid`, which the evaluator uses to form pairs.
Pairs are *independent* of `samples_full.json`: qids already used there are
skipped to avoid contaminating the cross-experiment story.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import (
    _build_missing,
    _build_sufficient,
    save_benchmark,
)
from oesc_rag.data.build_recovery import build_distractor_pairs
from oesc_rag.data.load_hotpotqa import load_hotpotqa_samples


def build_pairs(
    n_pairs: int,
    seed: int,
    cache_dir: str,
    skip_qids: set[str],
):
    # Buffer of 4x: some records fail _build_missing (need >=2 supporting paras)
    # and we skip qids already in samples_full.json.
    raw = load_hotpotqa_samples(n=n_pairs * 4 + len(skip_qids), seed=seed, cache_dir=cache_dir)
    pairs = []
    pair_idx = 0
    for record in raw:
        if pair_idx >= n_pairs:
            break
        if record["_id"] in skip_qids:
            continue
        sid_suff = f"pair_{pair_idx:04d}_suff"
        sid_miss = f"pair_{pair_idx:04d}_miss"
        suff = _build_sufficient(record, sid_suff)
        miss = _build_missing(record, sid_miss)
        if suff is None or miss is None:
            continue
        pairs.append(suff)
        pairs.append(miss)
        pair_idx += 1
    return pairs, pair_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=43,
                    help="Shuffle seed; pick different from samples_full (42) for independence")
    ap.add_argument("--out", type=str, default=None,
                    help="Output path; defaults depend on --distractors")
    ap.add_argument("--cache-dir", type=str, default="data/raw")
    ap.add_argument("--skip-source", type=str, default="data/benchmark/samples_full.json")
    ap.add_argument("--distractors", action="store_true",
                    help="Augment evidence_pool with within- and cross-record hard negatives "
                         "so blind retrieval pays a real recall cost.")
    ap.add_argument("--n-cross", type=int, default=6,
                    help="Number of cross-record BM25 hard negatives per sample (distractor mode)")
    args = ap.parse_args()

    out = args.out or (
        "data/benchmark/recovery_pairs_dev_distractor.json"
        if args.distractors else "data/benchmark/recovery_pairs_dev.json"
    )

    skip: set[str] = set()
    skip_path = Path(args.skip_source)
    if skip_path.exists():
        with skip_path.open("r", encoding="utf-8") as f:
            for s in json.load(f):
                qid = s.get("source_qid")
                if qid:
                    skip.add(qid)

    if args.distractors:
        pairs, n = build_distractor_pairs(
            n_pairs=args.n_pairs,
            seed=args.seed,
            cache_dir=args.cache_dir,
            skip_qids=skip,
            n_cross=args.n_cross,
        )
    else:
        pairs, n = build_pairs(
            n_pairs=args.n_pairs,
            seed=args.seed,
            cache_dir=args.cache_dir,
            skip_qids=skip,
        )
    save_benchmark(pairs, out)
    mode = f"distractor (n_cross={args.n_cross})" if args.distractors else "clean"
    print(f"Built {n} {mode} pairs ({len(pairs)} instances) -> {out}")
    if skip:
        print(f"Skipped {len(skip)} source_qids already used in {args.skip_source}")


if __name__ == "__main__":
    main()
