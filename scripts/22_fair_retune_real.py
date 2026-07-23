"""Fair external-validity re-tuning on OESC-Real (fully offline, zero API).

The headline OESC-Real run applied rule thresholds + a learned classifier that
were both tuned on the 240-sample synthetic benchmark, then transferred
zero-shot to 878 real samples. That handicaps OESC relative to baselines that
have no tunable thresholds (e.g. direct-llm). This script gives OESC the fair
protocol every tunable method deserves:

  1. Stratified train/test split by gold_state (seed-fixed, held-out test).
  2. Grid-search rule thresholds on TRAIN only (maximise action accuracy).
  3. Retrain the learned classifier on TRAIN features, evaluate on TEST.
  4. Score re-tuned rule, retrained learned, AND every baseline on the SAME
     held-out TEST indices.

All feature vectors already live in the stored result files, so no model is
re-run and no API call is made.

Output: data/results/real/fair_retune_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.rule_classifier import DEFAULT_THRESHOLDS, classify_state  # noqa: E402
from oesc_rag.controller.learned_classifier import LearnedClassifier  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import STATE_LABELS, STATE_TO_ACTION, StateFeatures  # noqa: E402


BASELINE_FILES = {
    "vanilla": "vanilla_results.json",
    "self-consistency": "self_consistency_results.json",
    "verifier-only": "verifier_only_results.json",
    "direct-llm": "direct_llm_results.json",
    "verifier-heuristic": "verifier_heuristic_results.json",
    "agentic-rag": "agentic_rag_results.json",
    "adaptive-rag": "adaptive_rag_results.json",
    "llm-classifier": "llm_classifier_results.json",
}


def _num_claims(r: dict) -> int:
    return sum(len(a.get("claims", [])) for a in r.get("candidate_answers", []))


def _stratified_split(ids_by_state: dict[str, list[str]], frac_train: float, seed: int):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for st, ids in sorted(ids_by_state.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        k = int(round(len(ids) * frac_train))
        train += ids[:k]
        test += ids[k:]
    return set(train), set(test)


def _action_acc(pred_actions: dict[str, str], gold_action: dict[str, str], subset: set[str]) -> float:
    n = sum(1 for sid in subset if sid in pred_actions)
    if n == 0:
        return 0.0
    c = sum(1 for sid in subset if pred_actions.get(sid) == gold_action[sid])
    return c / n


def _per_state_acc(pred_actions, gold_action, gold_state, subset):
    corr, tot = defaultdict(int), defaultdict(int)
    for sid in subset:
        if sid not in pred_actions:
            continue
        tot[gold_state[sid]] += 1
        if pred_actions[sid] == gold_action[sid]:
            corr[gold_state[sid]] += 1
    return {st: {"acc": (corr[st] / tot[st] if tot[st] else 0.0), "n": tot[st]} for st in tot}


def _rule_actions(feats, nclaims, tsens, thresholds, subset):
    out = {}
    for sid in subset:
        st = classify_state(
            feats[sid], thresholds=thresholds,
            num_claims=nclaims[sid], time_sensitive=tsens[sid],
        )
        out[sid] = STATE_TO_ACTION.get(st, "abstain")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/oesc_real.json")
    ap.add_argument("--results-dir", default="data/results/real")
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/results/real/fair_retune_report.json")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    gold_state = {sid: s.gold_state for sid, s in gold.items()}
    gold_action = {sid: s.gold_action for sid, s in gold.items()}
    tsens = {sid: is_time_sensitive(s.question) for sid, s in gold.items()}

    # Features + num_claims from the stored OESC rule run (same features all OESC variants saw)
    rule_raw = json.load(open(rd / "oesc_full_rule.json", encoding="utf-8"))
    feats = {r["sample_id"]: StateFeatures(**r["features"]) for r in rule_raw if "features" in r}
    nclaims = {r["sample_id"]: _num_claims(r) for r in rule_raw if "features" in r}

    common = [sid for sid in gold if sid in feats]
    ids_by_state = defaultdict(list)
    for sid in common:
        ids_by_state[gold_state[sid]].append(sid)
    train, test = _stratified_split(ids_by_state, args.frac_train, args.seed)
    print(f"n={len(common)}  train={len(train)}  test={len(test)}")

    # ---- 1. Grid-search rule thresholds on TRAIN ----
    grid = {
        "coverage": [0.2, 0.3, 0.4, 0.5],
        "support": [0.2, 0.3, 0.4, 0.5],
        "conflict": [0.25, 0.4, 0.6, 0.8],
        "intent_ambiguity": [0.15, 0.3, 0.5, 0.7],
    }
    keys = list(grid)
    best_t, best_train_acc = None, -1.0
    for combo in product(*[grid[k] for k in keys]):
        th = {**DEFAULT_THRESHOLDS, **dict(zip(keys, combo))}
        acts = _rule_actions(feats, nclaims, tsens, th, train)
        acc = _action_acc(acts, gold_action, train)
        if acc > best_train_acc:
            best_train_acc, best_t = acc, th

    default_cfg_t = {**DEFAULT_THRESHOLDS, "coverage": 0.5, "support": 0.5, "freshness": 0.2}
    rule_default_test = _rule_actions(feats, nclaims, tsens, default_cfg_t, test)
    rule_tuned_test = _rule_actions(feats, nclaims, tsens, best_t, test)

    # ---- 2. Retrain learned classifier on TRAIN, eval on TEST ----
    label_idx = {s: i for i, s in enumerate(STATE_LABELS)}
    Xtr = np.array([feats[sid].as_vector() for sid in train])
    ytr = np.array([label_idx[gold_state[sid]] for sid in train])
    learned_test = {}
    learned_report = {}
    for backend in ("logistic",):
        clf = LearnedClassifier(backend=backend)
        try:
            clf.fit(Xtr, ytr)
        except Exception as e:
            learned_report[backend] = f"fit-failed: {e}"
            continue
        acts = {}
        for sid in test:
            if nclaims[sid] == 0:
                st = "unanswerable"
            else:
                st = clf.predict(feats[sid])
            acts[sid] = STATE_TO_ACTION.get(st, "abstain")
        learned_test[backend] = acts
        learned_report[backend] = _action_acc(acts, gold_action, test)

    # ---- 3. Baselines on the SAME test split ----
    baseline_test_acc = {}
    baseline_per_state = {}
    baseline_pred = {}
    for name, fn in BASELINE_FILES.items():
        p = rd / fn
        if not p.exists():
            continue
        data = json.load(open(p, encoding="utf-8"))
        pa = {r["sample_id"]: r.get("predicted_action") for r in data if "predicted_action" in r}
        baseline_test_acc[name] = _action_acc(pa, gold_action, test)
        baseline_per_state[name] = _per_state_acc(pa, gold_action, gold_state, test)
        baseline_pred[name] = pa

    # ---- 4. Significance: bootstrap 95% CI + McNemar vs best OESC ----
    test_list = sorted(test)
    method_preds = {
        "oesc-rule (zero-shot 240 cfg)": rule_default_test,
        "oesc-rule (re-tuned on real train)": rule_tuned_test,
    }
    for _b, _acts in learned_test.items():
        method_preds[f"oesc-learned-{_b} (retrained)"] = _acts
    for _name, _pa in baseline_pred.items():
        method_preds[_name] = _pa

    def _correct_vec(pred):
        return np.array([1.0 if pred.get(sid) == gold_action[sid] else 0.0 for sid in test_list])

    corr = {m: _correct_vec(p) for m, p in method_preds.items()}
    rng = np.random.default_rng(args.seed)
    n_test = len(test_list)
    boot_idx = rng.integers(0, n_test, size=(10000, n_test))
    sig = {"bootstrap_ci95": {}, "mcnemar_vs_oesc_learned_logistic": {}}
    for m, v in corr.items():
        means = v[boot_idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        sig["bootstrap_ci95"][m] = [round(float(v.mean()), 4), round(float(lo), 4), round(float(hi), 4)]

    ref_key = "oesc-learned-logistic (retrained)"
    if ref_key in corr:
        try:
            from scipy.stats import binomtest

            def _mcp(b, c):
                return float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        except Exception:
            from math import erf, sqrt

            def _mcp(b, c):
                if b + c == 0:
                    return 1.0
                z = abs(b - c) / sqrt(b + c)
                return float(2 * (1 - 0.5 * (1 + erf(z / sqrt(2)))))

        a = corr[ref_key]
        for m, v in corr.items():
            if m == ref_key:
                continue
            bb = int(np.sum((a == 1) & (v == 0)))
            cc = int(np.sum((a == 0) & (v == 1)))
            sig["mcnemar_vs_oesc_learned_logistic"][m] = {
                "ref_only_correct": bb,
                "other_only_correct": cc,
                "p_value": round(_mcp(bb, cc), 5),
            }

    # ---- Report ----
    report = {
        "n_total": len(common), "n_train": len(train), "n_test": len(test),
        "best_thresholds": {k: best_t[k] for k in keys},
        "rule_train_acc_at_best": round(best_train_acc, 4),
        "test_action_acc": {
            "oesc-rule (zero-shot 240 cfg)": round(_action_acc(rule_default_test, gold_action, test), 4),
            "oesc-rule (re-tuned on real train)": round(_action_acc(rule_tuned_test, gold_action, test), 4),
            **{f"oesc-learned-{b} (retrained)": (round(v, 4) if isinstance(v, float) else v)
               for b, v in learned_report.items()},
            **{name: round(acc, 4) for name, acc in baseline_test_acc.items()},
        },
        "per_state_test": {
            "oesc-rule-zeroshot": _per_state_acc(rule_default_test, gold_action, gold_state, test),
            "oesc-rule-retuned": _per_state_acc(rule_tuned_test, gold_action, gold_state, test),
            **{f"oesc-learned-{b}": _per_state_acc(acts, gold_action, gold_state, test)
               for b, acts in learned_test.items()},
            **baseline_per_state,
        },
        "significance": sig,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TEST-split ActionAcc (held-out, fair) ===")
    for k, v in sorted(report["test_action_acc"].items(), key=lambda kv: -(kv[1] if isinstance(kv[1], float) else -1)):
        print(f"  {k:42s} {v}")
    print("\n=== Bootstrap 95% CI (ActionAcc) & McNemar vs oesc-learned-logistic ===")
    for m, (mean, lo, hi) in sorted(sig["bootstrap_ci95"].items(), key=lambda x: -x[1][0]):
        mc = sig["mcnemar_vs_oesc_learned_logistic"].get(m)
        ptxt = f"  McNemar p={mc['p_value']}" if mc else "  (reference)"
        print(f"  {m:42s} {mean:.4f} [{lo:.4f}, {hi:.4f}]{ptxt}")
    print(f"\nbest thresholds (train-fit): {report['best_thresholds']}")
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
