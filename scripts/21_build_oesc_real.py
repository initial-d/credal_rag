"""Build OESC-Real: a large all-real-source 6-state benchmark.

External-validity companion to the 240-sample headline benchmark. Composition:
  - sufficient / missing / unanswerable : HotpotQA (evidence-side perturbation,
    no LLM needed -- reuses build_benchmark._build_{sufficient,missing,unanswerable})
  - conflicting   : ConflictQA   (real_conflicting_conflictqa_150.json)
  - underspecified: AmbigQA      (real_underspecified_ambigqa_150.json)
  - outdated      : FreshQA      (real_outdated_freshqa_derived_128.json)

All six states come from naturally occurring QA resources; the only synthesis is
the standard HotpotQA evidence dropout for sufficient/missing/unanswerable, which
is the same construction used by every multi-hop sufficiency benchmark.

Output: data/benchmark/oesc_real.json
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import (  # noqa: E402
    build_benchmark,
    load_benchmark,
    save_benchmark,
)

REAL_FILES = {
    "conflicting": "data/benchmark/real_conflicting_conflictqa_150.json",
    "underspecified": "data/benchmark/real_underspecified_ambigqa_150.json",
    "outdated": "data/benchmark/real_outdated_freshqa_derived_128.json",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-state", type=int, default=150,
                    help="target count for HotpotQA sufficient/missing/unanswerable")
    ap.add_argument("--n-source", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/benchmark/oesc_real.json")
    args = ap.parse_args()

    # HotpotQA evidence-side states (no LLM client required)
    hotpot = build_benchmark(
        n_source=args.n_source,
        per_state=args.per_state,
        seed=args.seed,
        client=None,
        states=("sufficient", "missing", "unanswerable"),
    )
    print("HotpotQA states:", dict(Counter(s.gold_state for s in hotpot)))

    merged = list(hotpot)
    for state, path in REAL_FILES.items():
        sm = load_benchmark(path)
        merged.extend(sm)
        print(f"{state:16s} <- {path}  (+{len(sm)})")

    # id uniqueness guard
    ids = [s.id for s in merged]
    assert len(ids) == len(set(ids)), "duplicate sample ids across sources"

    save_benchmark(merged, args.out)
    print(f"\nOESC-Real: {len(merged)} samples -> {args.out}")
    print("state distribution:", dict(Counter(s.gold_state for s in merged)))


if __name__ == "__main__":
    main()
