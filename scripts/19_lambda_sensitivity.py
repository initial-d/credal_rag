"""Lambda-sensitivity of the cost-adjusted utility ranking.

The headline utility is U = CSAR - a*FAR - b*UCR - g*Cost - d*OAR. A reviewer
can dismiss any single (a,b,g,d) as cherry-picked. This script holds each
method's five utility *components* fixed (they are model outputs, not knobs) and
sweeps the penalty weights over a grid, recording which method is utility-optimal
at every grid point. The honest claim it supports: OESC is utility-optimal across
the reliability-weighted region of the weight space (higher FAR/UCR penalties),
and we report exactly where it is not (answer-greedy region with small penalties).

Zero API cost. Output: data/results/lambda_sensitivity.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import (  # noqa: E402
    correct_supported_answer_rate,
    false_answer_rate,
    over_abstention_rate,
    unsupported_claim_rate,
)


def _load_eval_module():
    path = ROOT / "scripts" / "04_evaluate.py"
    spec = importlib.util.spec_from_file_location("eval04", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()

DEFAULT_FILES = {
    "oesc-rule": "oesc_full_rule.json",
    "oesc-learned": "oesc_full_learned.json",
    "oesc-hybrid": "oesc_full_hybrid.json",
    "vanilla": "vanilla_results.json",
    "self-consistency": "self_consistency_results.json",
    "verifier-only": "verifier_only_results.json",
    "direct-llm": "direct_llm_results.json",
    "verifier-heuristic": "verifier_heuristic_results.json",
    "agentic-rag": "agentic_rag_results.json",
    "adaptive-rag": "adaptive_rag_results.json",
    "llm-classifier": "llm_classifier_results.json",
}

OESC = {"oesc-rule", "oesc-learned", "oesc-hybrid"}


def components(results, gold) -> dict[str, float]:
    n = len(results)
    avg_cost = sum(r.cost.get("llm_calls", 0.0) for r in results) / n if n else 0.0
    return {
        "csar": correct_supported_answer_rate(results, gold),
        "far": false_answer_rate(results, gold),
        "ucr": unsupported_claim_rate(results),
        "oar": over_abstention_rate(results, gold),
        "cost": avg_cost,
    }


def utility(c: dict[str, float], a: float, b: float, g: float, d: float) -> float:
    return c["csar"] - a * c["far"] - b * c["ucr"] - g * c["cost"] - d * c["oar"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--results-dir", default="data/results")
    ap.add_argument("--out", default="data/results/lambda_sensitivity.json")
    args = ap.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    rdir = Path(args.results_dir)

    comp = {}
    for method, fname in DEFAULT_FILES.items():
        p = rdir / fname
        if not p.exists():
            continue
        results = [r for r in EVAL._load_results(str(p)) if r.sample_id in gold]
        if results:
            comp[method] = components(results, gold)
    methods = list(comp.keys())

    # grids
    alphas = [round(x, 3) for x in np.linspace(0.0, 3.0, 31)]   # FAR penalty
    betas = [round(x, 3) for x in np.linspace(0.0, 2.0, 21)]    # UCR penalty
    gamma, delta = 0.01, 0.3

    heatmap = []          # rows over alpha, cols over beta: argmax method
    oesc_top_cells = 0
    hybrid_top_cells = 0
    total_cells = 0
    for a in alphas:
        row = []
        for b in betas:
            utils = {m: utility(comp[m], a, b, gamma, delta) for m in methods}
            best = max(utils, key=utils.get)
            row.append(best)
            total_cells += 1
            if best in OESC:
                oesc_top_cells += 1
            if best == "oesc-hybrid":
                hybrid_top_cells += 1
        heatmap.append(row)

    # crossover: smallest alpha (at default beta=0.5, delta, gamma) where an OESC
    # variant becomes the global utility argmax
    cross_alpha = None
    for a in [round(x, 3) for x in np.linspace(0.0, 3.0, 121)]:
        utils = {m: utility(comp[m], a, 0.5, gamma, delta) for m in methods}
        if max(utils, key=utils.get) in OESC:
            cross_alpha = a
            break

    # default-lambda ranking (a=1,b=0.5,g=0.01,d=0.3)
    default_utils = {m: utility(comp[m], 1.0, 0.5, gamma, delta) for m in methods}
    ranking = sorted(default_utils.items(), key=lambda kv: kv[1], reverse=True)

    report = {
        "benchmark": args.benchmark,
        "components": comp,
        "grid": {"alphas": alphas, "betas": betas, "gamma": gamma, "delta": delta},
        "heatmap_argmax": heatmap,
        "oesc_top_fraction": oesc_top_cells / total_cells,
        "hybrid_top_fraction": hybrid_top_cells / total_cells,
        "crossover_alpha_at_beta0.5": cross_alpha,
        "default_ranking": ranking,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Default-lambda (a=1,b=0.5,g=0.01,d=0.3) utility ranking:")
    for m, u in ranking:
        tag = " <-- OESC" if m in OESC else ""
        print(f"  {m:20s} U={u:+.3f}{tag}")
    print(f"\nOESC is utility-optimal in {oesc_top_cells}/{total_cells} "
          f"({100*oesc_top_cells/total_cells:.0f}%) of the (alpha,beta) grid cells.")
    print(f"oesc-hybrid specifically tops {hybrid_top_cells}/{total_cells} cells.")
    print(f"At beta=0.5, an OESC variant becomes utility-optimal once alpha >= {cross_alpha}.")
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
