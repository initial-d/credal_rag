"""Evaluate point means against set-valued independent-expert posteriors.

Input runs are produced by ``37_collect_independent_expert_posteriors.py``.
For action selection, point and credal representations use identical outer
folds, identical balanced one-vs-rest logistic classifiers, and identical
train-only regularization search.  For answer admission, symbolic scores are
evaluated without fitting: mean sufficient probability versus lower sufficient
probability and lower-minus-diameter.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.types import STATE_LABELS  # noqa: E402


def _tv_diameter(extremes: np.ndarray) -> float:
    return max(
        (0.5 * float(np.abs(extremes[i] - extremes[j]).sum())
         for i in range(len(extremes)) for j in range(i + 1, len(extremes))),
        default=0.0,
    )


def _model(c: float, seed: int) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
            solver="liblinear",
        ),
    )


def _select_c(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    cs: list[float],
    groups: np.ndarray | None = None,
) -> float:
    min_class = int(np.bincount(y)[np.bincount(y) > 0].min())
    n_splits = min(4, min_class)
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = lambda: splitter.split(X, y)
    else:
        group_counts = [len(np.unique(groups[y == cls])) for cls in np.unique(y)]
        n_splits = min(n_splits, min(group_counts))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = lambda: splitter.split(X, y, groups)
    best = (-math.inf, -math.inf, 1.0)
    for c in cs:
        fold_scores = []
        for train_idx, valid_idx in split_iter():
            clf = _model(c, seed)
            clf.fit(X[train_idx], y[train_idx])
            fold_scores.append(f1_score(y[valid_idx], _predict(clf, X[valid_idx]), average="macro", zero_division=0))
        key = (float(np.mean(fold_scores)), -abs(math.log10(c)), c)
        if key > best:
            best = key
    return float(best[2])


def _safe_probability(clf: Any, X: np.ndarray) -> np.ndarray:
    sufficient = list(STATE_LABELS).index("sufficient")
    classes = list(clf[-1].classes_)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return clf.predict_proba(X)[:, classes.index(sufficient)]


def _predict(clf: Any, X: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return clf.predict(X)


def _auc(safe: np.ndarray, scores: np.ndarray) -> float:
    safe = np.asarray(safe, dtype=bool)
    n_pos = int(np.sum(safe))
    n_neg = int(np.sum(~safe))
    if not n_pos or not n_neg:
        return 0.0
    ranks = rankdata(np.asarray(scores, dtype=float), method="average")
    return float((float(np.sum(ranks[safe])) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _bootstrap_delta(
    y: np.ndarray,
    point_pred: np.ndarray,
    credal_pred: np.ndarray,
    point_score: np.ndarray,
    credal_score: np.ndarray,
    n_boot: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    safe = y == list(STATE_LABELS).index("sufficient")
    acc_delta = []
    macro_f1_delta = []
    auc_delta = []
    unique_groups = np.unique(groups) if groups is not None else None
    for _ in range(n_boot):
        if unique_groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([np.flatnonzero(groups == group) for group in sampled_groups])
        acc_delta.append(float(np.mean(credal_pred[idx] == y[idx]) - np.mean(point_pred[idx] == y[idx])))
        macro_f1_delta.append(float(
            f1_score(y[idx], credal_pred[idx], average="macro", zero_division=0)
            - f1_score(y[idx], point_pred[idx], average="macro", zero_division=0)
        ))
        if len(np.unique(safe[idx])) == 2:
            auc_delta.append(float(_auc(safe[idx], credal_score[idx]) - _auc(safe[idx], point_score[idx])))

    def stats(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs)
        return {
            "mean": float(arr.mean()),
            "ci95_low": float(np.quantile(arr, 0.025)),
            "ci95_high": float(np.quantile(arr, 0.975)),
            "probability_positive": float(np.mean(arr > 0)),
        }
    return {
        "action_accuracy": stats(acc_delta),
        "macro_f1": stats(macro_f1_delta),
        "answer_auc": stats(auc_delta),
    }


def _mcnemar(y: np.ndarray, point: np.ndarray, credal: np.ndarray) -> dict[str, Any]:
    point_ok = point == y
    credal_ok = credal == y
    point_only = int(np.sum(point_ok & ~credal_ok))
    credal_only = int(np.sum(~point_ok & credal_ok))
    p = float(binomtest(min(point_only, credal_only), point_only + credal_only, 0.5).pvalue) if point_only + credal_only else 1.0
    return {"point_only_correct": point_only, "credal_only_correct": credal_only, "exact_p": p}


def _collision_probe(
    centers: np.ndarray,
    diameters: np.ndarray,
    safe: np.ndarray,
    point_score: np.ndarray,
    credal_score: np.ndarray,
) -> dict[str, Any]:
    safe_ids = np.flatnonzero(safe)
    unsafe_ids = np.flatnonzero(~safe)
    candidates = []
    for i in safe_ids:
        distances = np.linalg.norm(centers[unsafe_ids] - centers[i], axis=1)
        for pos in np.argsort(distances)[: min(8, len(unsafe_ids))]:
            candidates.append((float(distances[pos]), int(i), int(unsafe_ids[pos])))
    candidates.sort()
    used_safe: set[int] = set()
    used_unsafe: set[int] = set()
    pairs = []
    for distance, i, j in candidates:
        if i not in used_safe and j not in used_unsafe:
            used_safe.add(i)
            used_unsafe.add(j)
            pairs.append((i, j, distance))
    pairs = pairs[: max(1, len(pairs) // 2)]
    return {
        "n_pairs": len(pairs),
        "mean_center_distance": float(np.mean([d for _, _, d in pairs])),
        "max_center_distance": float(max(d for _, _, d in pairs)),
        "safe_smaller_diameter_rate": float(np.mean([diameters[i] < diameters[j] for i, j, _ in pairs])),
        "point_order_accuracy": float(np.mean([point_score[i] > point_score[j] for i, j, _ in pairs])),
        "credal_order_accuracy": float(np.mean([credal_score[i] > credal_score[j] for i, j, _ in pairs])),
    }


def _evaluate(label: str, benchmark_path: str, posterior_path: str, args: argparse.Namespace) -> dict[str, Any]:
    samples = {s.id: s for s in load_benchmark(str(ROOT / benchmark_path))}
    posterior_paths = [value.strip() for value in posterior_path.split(";") if value.strip()]
    records = []
    for path in posterior_paths:
        records.extend(json.loads((ROOT / path).read_text(encoding="utf-8")))
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if not record.get("error") and record.get("sample_id") in samples:
            record = dict(record)
            record["expert_key"] = f"{record.get('model', 'unknown')}::{record['expert']}"
            by_id[record["sample_id"]].append(record)
    expected_experts = max(Counter(len(v) for v in by_id.values()), default=0)
    ids = sorted(sid for sid, rows in by_id.items() if len(rows) == expected_experts)
    if expected_experts < 2 or not ids:
        raise ValueError(f"{label}: no complete multi-expert samples")

    centers = []
    lowers = []
    uppers = []
    diameters = []
    for sid in ids:
        ordered = sorted(by_id[sid], key=lambda r: r["expert_key"])
        extremes = np.asarray([[float(r["probabilities"][s]) for s in STATE_LABELS] for r in ordered], dtype=float)
        centers.append(extremes.mean(axis=0))
        lowers.append(extremes.min(axis=0))
        uppers.append(extremes.max(axis=0))
        diameters.append(_tv_diameter(extremes))
    centers = np.asarray(centers)
    lowers = np.asarray(lowers)
    uppers = np.asarray(uppers)
    diameters = np.asarray(diameters)
    point_static = centers
    credal_static = np.concatenate([centers, lowers, uppers, diameters[:, None]], axis=1)
    if args.dynamic:
        id_to_index = {sid: idx for idx, sid in enumerate(ids)}
        previous = np.arange(len(ids))
        for idx, sid in enumerate(ids):
            match = re.match(r"^(.*)__r(\d+)$", sid)
            if match and int(match.group(2)) > 0:
                previous_id = f"{match.group(1)}__r{int(match.group(2)) - 1}"
                previous[idx] = id_to_index.get(previous_id, idx)
        point_X = np.concatenate([point_static, point_static - point_static[previous]], axis=1)
        credal_X = np.concatenate([credal_static, credal_static - credal_static[previous]], axis=1)
    else:
        point_X = point_static
        credal_X = credal_static
    label_to_idx = {state: i for i, state in enumerate(STATE_LABELS)}
    y = np.asarray([label_to_idx[samples[sid].gold_state] for sid in ids], dtype=int)
    safe = y == label_to_idx["sufficient"]
    groups = np.asarray([sid.rsplit("__r", 1)[0] if "__r" in sid else sid for sid in ids])
    grouped = len(np.unique(groups)) < len(groups)

    point_pred = np.zeros(len(ids), dtype=int)
    credal_pred = np.zeros(len(ids), dtype=int)
    point_learned_score = np.zeros(len(ids), dtype=float)
    credal_learned_score = np.zeros(len(ids), dtype=float)
    point_cs = []
    credal_cs = []
    cs = [float(x) for x in args.cs.split(",")]
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
        outer_splits = splitter.split(point_X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
        outer_splits = splitter.split(point_X, y)
    for fold, (train_idx, test_idx) in enumerate(outer_splits):
        inner_groups = groups[train_idx] if grouped else None
        point_c = _select_c(point_X[train_idx], y[train_idx], args.seed + fold, cs, inner_groups)
        credal_c = _select_c(credal_X[train_idx], y[train_idx], args.seed + fold, cs, inner_groups)
        point_clf = _model(point_c, args.seed + fold)
        credal_clf = _model(credal_c, args.seed + fold)
        point_clf.fit(point_X[train_idx], y[train_idx])
        credal_clf.fit(credal_X[train_idx], y[train_idx])
        point_pred[test_idx] = _predict(point_clf, point_X[test_idx])
        credal_pred[test_idx] = _predict(credal_clf, credal_X[test_idx])
        point_learned_score[test_idx] = _safe_probability(point_clf, point_X[test_idx])
        credal_learned_score[test_idx] = _safe_probability(credal_clf, credal_X[test_idx])
        point_cs.append(point_c)
        credal_cs.append(credal_c)

    sufficient = label_to_idx["sufficient"]
    point_symbolic = centers[:, sufficient]
    lower_symbolic = lowers[:, sufficient]
    lower_diameter = lower_symbolic - diameters
    return {
        "label": label,
        "benchmark": benchmark_path,
        "posteriors": posterior_paths,
        "n": len(ids),
        "n_groups": int(len(np.unique(groups))),
        "grouped_evaluation": grouped,
        "dynamic_representation": bool(args.dynamic),
        "n_experts": expected_experts,
        "point": {
            "dimensions": int(point_X.shape[1]),
            "action_accuracy": float(np.mean(point_pred == y)),
            "macro_f1": float(f1_score(y, point_pred, average="macro", zero_division=0)),
            "learned_answer_auc": _auc(safe, point_learned_score),
            "symbolic_answer_auc": _auc(safe, point_symbolic),
            "selected_c_counts": dict(Counter(str(c) for c in point_cs)),
        },
        "credal": {
            "dimensions": int(credal_X.shape[1]),
            "action_accuracy": float(np.mean(credal_pred == y)),
            "macro_f1": float(f1_score(y, credal_pred, average="macro", zero_division=0)),
            "learned_answer_auc": _auc(safe, credal_learned_score),
            "lower_answer_auc": _auc(safe, lower_symbolic),
            "lower_diameter_answer_auc": _auc(safe, lower_diameter),
            "selected_c_counts": dict(Counter(str(c) for c in credal_cs)),
        },
        "paired": {
            "bootstrap_delta": _bootstrap_delta(
                y, point_pred, credal_pred, point_learned_score, credal_learned_score,
                args.bootstrap, args.seed, groups if grouped else None
            ),
            "mcnemar": _mcnemar(y, point_pred, credal_pred),
        },
        "collision_probe": _collision_probe(centers, diameters, safe, point_symbolic, lower_diameter),
    }


def _fmt_delta(x: dict[str, float]) -> str:
    return f"{x['mean']:+.3f} [{x['ci95_low']:+.3f}, {x['ci95_high']:+.3f}]"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Independent-expert point versus credal evaluation",
        "",
        "| Run | N | Experts | Point ActionAcc | Credal ActionAcc | Delta [95% CI] | Point Macro-F1 | Credal Macro-F1 | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in report["runs"]:
        lines.append(
            f"| {run['label']} | {run['n']} | {run['n_experts']} | {run['point']['action_accuracy']:.3f} | "
            f"{run['credal']['action_accuracy']:.3f} | {_fmt_delta(run['paired']['bootstrap_delta']['action_accuracy'])} | "
            f"{run['point']['macro_f1']:.3f} | {run['credal']['macro_f1']:.3f} | {run['paired']['mcnemar']['exact_p']:.3g} |"
        )
    lines += [
        "",
        "## Answer admission",
        "",
        "| Run | Point symbolic AUC | Lower AUC | Lower-diameter AUC | Point learned AUC | Credal learned AUC | Learned delta [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in report["runs"]:
        lines.append(
            f"| {run['label']} | {run['point']['symbolic_answer_auc']:.3f} | {run['credal']['lower_answer_auc']:.3f} | "
            f"{run['credal']['lower_diameter_answer_auc']:.3f} | {run['point']['learned_answer_auc']:.3f} | "
            f"{run['credal']['learned_answer_auc']:.3f} | {_fmt_delta(run['paired']['bootstrap_delta']['answer_auc'])} |"
        )
    lines += [
        "",
        "## Point-collision probe",
        "",
        "| Run | Pairs | Mean center distance | Safe smaller diameter | Point ordering | Credal ordering |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run in report["runs"]:
        c = run["collision_probe"]
        lines.append(
            f"| {run['label']} | {c['n_pairs']} | {c['mean_center_distance']:.4f} | "
            f"{c['safe_smaller_diameter_rate']:.3f} | {c['point_order_accuracy']:.3f} | {c['credal_order_accuracy']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help="label,benchmark_json,posterior_json (repeat for each environment)",
    )
    ap.add_argument("--outer-folds", type=int, default=6)
    ap.add_argument("--cs", default="0.03,0.1,0.3,1,3,10")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260718)
    ap.add_argument(
        "--dynamic",
        action="store_true",
        help="Append within-sample changes from the previous retrieval round to both matched representations.",
    )
    ap.add_argument("--out", default="data/results/independent_expert_representation.json")
    ap.add_argument("--markdown-out", default="data/results/independent_expert_representation.md")
    args = ap.parse_args()
    runs = []
    for spec in args.run:
        label, benchmark, posteriors = spec.split(",", 2)
        print(f"[run] {label}")
        runs.append(_evaluate(label, benchmark, posteriors, args))
    report = {
        "strict_no_leakage": True,
        "same_classifier": "standardized balanced one-vs-rest logistic regression",
        "runs": runs,
    }
    out_path = ROOT / args.out
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_markdown(report, md_path)
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
