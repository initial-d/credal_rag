"""Cross-backbone robustness: ActionAcc / FAR with bootstrap 95% CI.

Reads the OESC-rule results produced with different backbone LLMs on the
same 240-sample OpenEvidenceStateQA benchmark and reports, per backbone,
the point estimate and a percentile bootstrap CI for ActionAcc and FAR.

Point estimates reuse evaluation.metrics.summarize so the numbers match
the headline tables; the CI is computed by resampling sample_ids.

Usage:
    PYTHONUTF8=1 python scripts/23_cross_backbone_ci.py \
        --benchmark data/benchmark/samples_full.json \
        --results-dir data/results \
        --out data/results/cross_backbone_ci.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402


BACKBONES = {
    "default-chat-model (main)": "oesc_full_rule.json",
    "cross-model-a": "cross_model_a_rule.json",
    "cross-model-b": "cross_model_b_rule.json",
    "cross-model-e": "cross_model_e_rule.json",
    "cross-model-d": "cross_model_d_rule.json",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--results-dir", default="data/results")
    ap.add_argument("--out", default="data/results/cross_backbone_ci.json")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    ga = {s.id: s.gold_action for s in samples}
    rng = np.random.default_rng(args.seed)
    rd = Path(args.results_dir)

    out: dict = {}
    print(f"{'backbone':22s} {'n':>4s}   {'ActionAcc [95% CI]':22s}  {'FAR [95% CI]':22s}")
    for name, fn in BACKBONES.items():
        p = rd / fn
        if not p.exists():
            continue
        data = json.load(open(p, encoding="utf-8"))
        data = [r for r in data if "predicted_action" in r and r.get("sample_id") in ga]
        if len(data) < 50:
            continue
        ids = [r["sample_id"] for r in data]
        pred = {r["sample_id"]: r["predicted_action"] for r in data}

        corr = np.array([1.0 if pred[i] == ga[i] else 0.0 for i in ids])
        nonans = np.array([1.0 if ga[i] != "answer" else 0.0 for i in ids])
        fans = np.array([1.0 if (ga[i] != "answer" and pred[i] == "answer") else 0.0 for i in ids])
        aa_pt = float(corr.mean())
        far_pt = float(fans.sum() / nonans.sum()) if nonans.sum() > 0 else 0.0
        n = len(ids)
        bidx = rng.integers(0, n, size=(args.bootstrap, n))
        aa_b = corr[bidx].mean(axis=1)
        denom = nonans[bidx].sum(axis=1)
        far_b = np.divide(fans[bidx].sum(axis=1), denom, out=np.zeros(args.bootstrap), where=denom > 0)
        aa_lo, aa_hi = np.percentile(aa_b, [2.5, 97.5])
        far_lo, far_hi = np.percentile(far_b, [2.5, 97.5])

        out[name] = {
            "n": n,
            "action_accuracy": [round(aa_pt, 4), round(float(aa_lo), 4), round(float(aa_hi), 4)],
            "false_answer_rate": [round(far_pt, 4), round(float(far_lo), 4), round(float(far_hi), 4)],
        }
        print(f"{name:22s} {n:4d}   {aa_pt:.3f} [{aa_lo:.3f}, {aa_hi:.3f}]   {far_pt:.3f} [{far_lo:.3f}, {far_hi:.3f}]")

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
