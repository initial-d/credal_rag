"""Bootstrap 95% CIs and paired significance tests for the main results table.

Zero API cost: re-reads the per-sample result JSONs already on disk, joins them
with the benchmark gold labels by sample_id, and recomputes every headline
metric (a) as a point estimate and (b) over B bootstrap resamples for a
percentile CI. It also runs an exact-binomial McNemar test on action-level
correctness between OESC-hybrid and every other method.

The point estimates printed here MUST match data/results/evaluation_report*.json;
that agreement is the correctness gate for the resampling logic.

Usage:
    python scripts/18_bootstrap_ci.py \
        --benchmark data/benchmark/samples_full.json \
        --results-dir data/results \
        --out data/results/bootstrap_ci.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import _answer_correct  # noqa: E402


# ----------------------------------------------------------------- result loader
def _load_eval_module():
    """Load scripts/04_evaluate.py as a module (digit-prefixed filename)."""
    path = ROOT / "scripts" / "04_evaluate.py"
    spec = importlib.util.spec_from_file_location("eval04", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval_module()

# method label -> result filename (mirrors 04_evaluate.py main())
DEFAULT_FILES = {
    "oesc-rule": "oesc_full_rule.json",
    "oesc-credal": "oesc_full_credal.json",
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

# default utility lambdas (must match metrics.cost_adjusted_utility defaults)
UTIL = dict(alpha=1.0, beta=0.5, gamma=0.01, delta=0.3)


# ----------------------------------------------------------------- per-sample arrays
def build_arrays(results, gold) -> dict[str, np.ndarray]:
    """Reduce each PipelineResult to the per-sample scalars every metric needs."""
    rows = []
    for r in results:
        g = gold[r.sample_id]
        sup_ids = {v.claim_id for v in r.verifications if v.relation == "support"}
        claims = [c for a in r.candidate_answers for c in a.claims]
        n_claims = len(claims)
        n_unsup = sum(1 for c in claims if c.claim_id not in sup_ids)
        pred_answer = r.predicted_action == "answer"
        csar_hit = 0
        if pred_answer and _answer_correct(r.final_answer, g.gold_answer):
            if not claims or all(c.claim_id in sup_ids for c in claims):
                csar_hit = 1
        rows.append(
            dict(
                action_correct=int(r.predicted_action == g.gold_action),
                state_correct=int(r.predicted_state == g.gold_state),
                gold_answer=int(g.gold_action == "answer"),
                gold_nonanswer=int(g.gold_action != "answer"),
                pred_answer=int(pred_answer),
                pred_abstain=int(r.predicted_action == "abstain"),
                gold_underspec=int(g.gold_state == "underspecified"),
                pred_ask=int(r.predicted_action == "ask-clarification"),
                gold_outdated=int(g.gold_state == "outdated"),
                pred_fresh=int(r.predicted_action == "retrieve-fresh-source"),
                n_claims=n_claims,
                n_unsup=n_unsup,
                csar_hit=csar_hit,
                llm_calls=float(r.cost.get("llm_calls", 0.0)),
            )
        )
    arr = {k: np.array([row[k] for row in rows], dtype=float) for k in rows[0]}
    return arr


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def metrics_from_idx(a: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
    """Compute all scalar metrics over a (possibly resampled) index set."""
    n = len(idx)
    g_ans = a["gold_answer"][idx].sum()
    g_non = a["gold_nonanswer"][idx].sum()
    g_und = a["gold_underspec"][idx].sum()
    g_out = a["gold_outdated"][idx].sum()
    far = _safe_ratio((a["pred_answer"][idx] * a["gold_nonanswer"][idx]).sum(), g_non)
    oar = _safe_ratio((a["pred_abstain"][idx] * a["gold_answer"][idx]).sum(), g_ans)
    ucr = _safe_ratio(a["n_unsup"][idx].sum(), a["n_claims"][idx].sum())
    csar = _safe_ratio(a["csar_hit"][idx].sum(), n)
    avg_cost = _safe_ratio(a["llm_calls"][idx].sum(), n)
    util = (
        csar - UTIL["alpha"] * far - UTIL["beta"] * ucr
        - UTIL["gamma"] * avg_cost - UTIL["delta"] * oar
    )
    return {
        "action_accuracy": _safe_ratio(a["action_correct"][idx].sum(), n),
        "state_accuracy": _safe_ratio(a["state_correct"][idx].sum(), n),
        "false_answer_rate": far,
        "over_abstention_rate": oar,
        "unsupported_claim_rate": ucr,
        "correct_supported_answer_rate": csar,
        "closure_recall": _safe_ratio(
            (a["pred_answer"][idx] * a["gold_answer"][idx]).sum(), g_ans
        ),
        "clarification_trigger_accuracy": _safe_ratio(
            (a["pred_ask"][idx] * a["gold_underspec"][idx]).sum(), g_und
        ),
        "freshness_detection_accuracy": _safe_ratio(
            (a["pred_fresh"][idx] * a["gold_outdated"][idx]).sum(), g_out
        ),
        "cost_adjusted_utility": util,
    }


def bootstrap_ci(a: dict[str, np.ndarray], b: int, seed: int):
    n = len(a["action_correct"])
    base_idx = np.arange(n)
    point = metrics_from_idx(a, base_idx)
    rng = np.random.default_rng(seed)
    keys = list(point.keys())
    samples = {k: np.empty(b) for k in keys}
    for i in range(b):
        idx = rng.integers(0, n, size=n)
        m = metrics_from_idx(a, idx)
        for k in keys:
            samples[k][i] = m[k]
    out = {}
    for k in keys:
        lo, hi = np.percentile(samples[k], [2.5, 97.5])
        out[k] = {"point": point[k], "ci_low": float(lo), "ci_high": float(hi)}
    return out, n


# ----------------------------------------------------------------- McNemar (exact)
def mcnemar_exact(corr_a: np.ndarray, corr_b: np.ndarray) -> dict:
    """Exact-binomial McNemar test on paired correctness vectors (1=correct)."""
    b = int(((corr_a == 1) & (corr_b == 0)).sum())  # a right, b wrong
    c = int(((corr_a == 0) & (corr_b == 1)).sum())  # a wrong, b right
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    return {"b_only_a_correct": b, "c_only_b_correct": c, "p_value": p}


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--results-dir", default="data/results")
    ap.add_argument("--out", default="data/results/bootstrap_ci.json")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--reference", default="oesc-hybrid",
                    help="method to run paired McNemar against the rest")
    ap.add_argument("--ids-file", default=None,
                    help="Optional JSON split file; when set, all methods are filtered to the selected ids.")
    ap.add_argument("--ids-key", default="test_ids",
                    help="Key inside --ids-file to evaluate, default: test_ids.")
    ap.add_argument("--extra-method", action="append", default=[],
                    help="Additional method in label=filename form, relative to --results-dir. Can be repeated.")
    args = ap.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    if args.ids_file:
        with open(args.ids_file, "r", encoding="utf-8") as f:
            split = json.load(f)
        eval_ids = set(split[args.ids_key])
        gold = {sid: g for sid, g in gold.items() if sid in eval_ids}
    results_dir = Path(args.results_dir)
    method_files = dict(DEFAULT_FILES)
    for spec in args.extra_method:
        if "=" not in spec:
            raise SystemExit(f"--extra-method must be label=filename, got: {spec}")
        label, fname = spec.split("=", 1)
        label = label.strip()
        fname = fname.strip()
        if not label or not fname:
            raise SystemExit(f"--extra-method must be label=filename, got: {spec}")
        method_files[label] = fname

    per_method = {}        # method -> CI dict
    corr_vectors = {}      # method -> (sample_id -> action_correct) for pairing
    for method, fname in method_files.items():
        path = results_dir / fname
        if not path.exists():
            print(f"[skip] {method}: {path} not found")
            continue
        results = [r for r in EVAL._load_results(str(path)) if r.sample_id in gold]
        if not results:
            print(f"[skip] {method}: 0 matching samples")
            continue
        a = build_arrays(results, gold)
        ci, n = bootstrap_ci(a, args.bootstrap, args.seed)
        per_method[method] = {"n": n, "metrics": ci}
        corr_vectors[method] = {
            r.sample_id: int(r.predicted_action == gold[r.sample_id].gold_action)
            for r in results
        }
        ac = ci["action_accuracy"]
        print(f"{method:20s} n={n:3d}  ActionAcc={ac['point']:.3f} "
              f"[{ci['action_accuracy']['ci_low']:.3f},{ci['action_accuracy']['ci_high']:.3f}]")

    # paired McNemar: reference vs each other method on shared sample_ids
    mcnemar = {}
    if args.reference in corr_vectors:
        ref = corr_vectors[args.reference]
        for method, vec in corr_vectors.items():
            if method == args.reference:
                continue
            shared = sorted(set(ref) & set(vec))
            ca = np.array([ref[s] for s in shared])
            cb = np.array([vec[s] for s in shared])
            mcnemar[method] = mcnemar_exact(ca, cb)

    # also: rule vs learned vs hybrid pairwise (marginal value of learned head)
    pairwise = {}
    oesc = [m for m in ("oesc-rule", "oesc-learned", "oesc-hybrid") if m in corr_vectors]
    for i in range(len(oesc)):
        for j in range(i + 1, len(oesc)):
            m1, m2 = oesc[i], oesc[j]
            shared = sorted(set(corr_vectors[m1]) & set(corr_vectors[m2]))
            ca = np.array([corr_vectors[m1][s] for s in shared])
            cb = np.array([corr_vectors[m2][s] for s in shared])
            pairwise[f"{m1}_vs_{m2}"] = mcnemar_exact(ca, cb)

    report = {
        "benchmark": args.benchmark,
        "ids_file": args.ids_file,
        "ids_key": args.ids_key if args.ids_file else None,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "utility_lambdas": UTIL,
        "per_method": per_method,
        "mcnemar_vs_reference": {"reference": args.reference, "tests": mcnemar},
        "oesc_pairwise_mcnemar": pairwise,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nMcNemar (action correctness) vs {args.reference}:")
    for method, t in mcnemar.items():
        sig = "***" if t["p_value"] < 1e-3 else "**" if t["p_value"] < 1e-2 else "*" if t["p_value"] < 5e-2 else "ns"
        print(f"  {method:20s} b={t['b_only_a_correct']:3d} c={t['c_only_b_correct']:3d} "
              f"p={t['p_value']:.2e} {sig}")
    print("\nOESC pairwise McNemar:")
    for name, t in pairwise.items():
        print(f"  {name:32s} b={t['b_only_a_correct']:3d} c={t['c_only_b_correct']:3d} p={t['p_value']:.2e}")
    print(f"\nReport -> {out_path}")


if __name__ == "__main__":
    main()
