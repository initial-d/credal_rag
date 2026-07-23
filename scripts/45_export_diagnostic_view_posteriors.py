"""Export deterministic separated diagnostic views in expert-posterior format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.credal_controller import separated_extreme_distributions
from oesc_rag.data.build_benchmark import load_benchmark
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive
from oesc_rag.types import STATE_LABELS, StateFeatures


EXPERT_NAMES = (
    "sufficiency",
    "missingness",
    "conflict",
    "ambiguity",
    "freshness",
    "exhaustion",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = {
        sample.id: sample
        for sample in load_benchmark(str(ROOT / args.benchmark))
    }
    rows = json.loads((ROOT / args.results).read_text(encoding="utf-8"))
    exported = []
    for row in rows:
        sample_id = row.get("sample_id")
        if sample_id not in samples or not row.get("features"):
            continue
        features = StateFeatures(**row["features"])
        distributions = separated_extreme_distributions(
            features,
            time_sensitive=is_time_sensitive(samples[sample_id].question),
        )
        for expert_name, distribution in zip(EXPERT_NAMES, distributions):
            exported.append(
                {
                    "sample_id": sample_id,
                    "model": "deterministic-separated-diagnostics",
                    "expert": expert_name,
                    "probabilities": {
                        state: float(distribution[index])
                        for index, state in enumerate(STATE_LABELS)
                    },
                }
            )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(exported, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "samples": len(exported) // len(EXPERT_NAMES),
                "records": len(exported),
                "out": str(out_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
