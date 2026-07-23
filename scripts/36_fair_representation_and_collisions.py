"""Fair point-versus-credal representation tests and point-collision probes.

This script is deliberately offline.  It uses the same logged diagnostic rows,
the same outer folds, the same one-vs-rest logistic classifier, and the same
train-only hyperparameter search for every representation.  The only changing
quantity is the representation supplied to the classifier.

It also constructs a mechanism probe from cross-label nearest neighbours in
point-center space.  These pairs have nearly identical point summaries but
opposite answer-admission labels; a useful credal representation should order
the safe member above the unsafe member more often than the point model.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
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

from oesc_rag.controller.credal_controller import bounded_contraction_ratio, credal_diagnostics  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import STATE_LABELS, StateFeatures  # noqa: E402


DATASETS = {
    "esc": {
        "benchmark": "data/benchmark/samples_full.json",
        "results": "data/results/oesc_full_rule_boundary.json",
    },
    "real": {
        "benchmark": "data/benchmark/oesc_real.json",
        "results": "data/results/real/oesc_full_rule_boundary.json",
    },
}

REPRESENTATIONS = (
    "raw_signature",
    "raw_dynamic",
    "point_static",
    "point_static_matched",
    "point_dynamic",
    "point_dynamic_matched",
    "credal_static",
    "credal_dynamic",
)


def _previous_features(row: dict[str, Any]) -> StateFeatures | None:
    for rr in reversed((row.get("rounds") or [])[:-1]):
        if rr.get("features"):
            return StateFeatures(**rr["features"])
    return None


def _geometry(row: dict[str, Any], sample: Any, expert_mode: str) -> dict[str, np.ndarray | float]:
    current = StateFeatures(**row["features"])
    previous = _previous_features(row)
    time_sensitive = is_time_sensitive(sample.question)
    diag = credal_diagnostics(
        current,
        previous_features=previous,
        time_sensitive=time_sensitive,
        expert_mode=expert_mode,
    )
    center = np.asarray([diag.center[s] for s in STATE_LABELS], dtype=float)
    lower = np.asarray([diag.lower[s] for s in STATE_LABELS], dtype=float)
    upper = np.asarray([diag.upper[s] for s in STATE_LABELS], dtype=float)

    if previous is None:
        previous_center = center.copy()
        previous_raw = np.asarray(current.as_vector(), dtype=float)
        has_previous = 0.0
    else:
        previous_diag = credal_diagnostics(
            previous,
            time_sensitive=time_sensitive,
            expert_mode=expert_mode,
        )
        previous_center = np.asarray([previous_diag.center[s] for s in STATE_LABELS], dtype=float)
        previous_raw = np.asarray(previous.as_vector(), dtype=float)
        has_previous = 1.0
    return {
        "raw": np.asarray(current.as_vector(), dtype=float),
        "center": center,
        "previous_center": previous_center,
        "previous_raw": previous_raw,
        "lower": lower,
        "upper": upper,
        "diameter": float(diag.diameter),
        "contraction_ratio": bounded_contraction_ratio(diag.contraction_ratio),
        "center_shift": float(diag.center_shift) if diag.center_shift is not None else 0.0,
        "triggered_shift": float(diag.triggered_shift),
        "has_previous": has_previous,
    }


def _vector(g: dict[str, np.ndarray | float], representation: str) -> np.ndarray:
    center = np.asarray(g["center"], dtype=float)
    previous_center = np.asarray(g["previous_center"], dtype=float)
    if representation == "raw_signature":
        return np.asarray(g["raw"], dtype=float)
    if representation == "raw_dynamic":
        raw = np.asarray(g["raw"], dtype=float)
        previous_raw = np.asarray(g["previous_raw"], dtype=float)
        return np.concatenate([raw, previous_raw, raw - previous_raw, [float(g["has_previous"])]])
    if representation == "point_static":
        return center
    if representation == "point_static_matched":
        interactions = np.asarray(
            [center[i] * center[j] for i in range(len(center)) for j in range(i + 1, len(center))],
            dtype=float,
        )
        # 6 centers + 6 squares + 7 fixed interactions = 19 dimensions,
        # exactly matching credal_static without adding set information.
        return np.concatenate([center, center ** 2, interactions[:7]])
    if representation == "point_dynamic":
        return np.concatenate([center, previous_center, center - previous_center, [float(g["has_previous"])]]).astype(float)
    if representation == "point_dynamic_matched":
        base = np.concatenate(
            [center, previous_center, center - previous_center, [float(g["has_previous"])]]
        ).astype(float)
        # Match credal_dynamic's 23 dimensions using point-only terms.
        return np.concatenate([base, center[:4] ** 2])
    static = np.concatenate(
        [center, np.asarray(g["lower"], dtype=float), np.asarray(g["upper"], dtype=float), [float(g["diameter"])]]
    )
    if representation == "credal_static":
        return static
    if representation == "credal_dynamic":
        return np.concatenate(
            [
                static,
                [
                    float(g["contraction_ratio"]),
                    float(g["center_shift"]),
                    float(g["triggered_shift"]),
                    float(g["has_previous"]),
                ],
            ]
        ).astype(float)
    raise ValueError(representation)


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
    counts = np.bincount(y)
    nonzero = counts[counts > 0]
    n_splits = min(4, int(nonzero.min()))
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
        scores = []
        for train_idx, valid_idx in split_iter():
            clf = _model(c, seed)
            clf.fit(X[train_idx], y[train_idx])
            pred = _predict(clf, X[valid_idx])
            scores.append(float(f1_score(y[valid_idx], pred, average="macro", zero_division=0)))
        key = (float(np.mean(scores)), -abs(math.log10(c)), c)
        if key > best:
            best = key
    return float(best[2])


def _safe_probability(clf: Any, X: np.ndarray) -> np.ndarray:
    sufficient_idx = list(STATE_LABELS).index("sufficient")
    classes = list(clf[-1].classes_)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return clf.predict_proba(X)[:, classes.index(sufficient_idx)]


def _predict(clf: Any, X: np.ndarray) -> np.ndarray:
    # Some macOS Accelerate / NumPy 2 builds emit spurious floating-point
    # warnings in finite dense matrix products used by sklearn prediction.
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
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    safe = y == list(STATE_LABELS).index("sufficient")
    action_deltas: list[float] = []
    auc_deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        action_deltas.append(float(np.mean(credal_pred[idx] == y[idx]) - np.mean(point_pred[idx] == y[idx])))
        if len(np.unique(safe[idx])) == 2:
            auc_deltas.append(
                float(_auc(safe[idx], credal_score[idx]) - _auc(safe[idx], point_score[idx]))
            )

    def interval(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=float)
        return {
            "mean": float(np.mean(arr)),
            "ci95_low": float(np.quantile(arr, 0.025)),
            "ci95_high": float(np.quantile(arr, 0.975)),
            "probability_positive": float(np.mean(arr > 0)),
        }

    return {"action_accuracy": interval(action_deltas), "safe_auc": interval(auc_deltas)}


def _mcnemar(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    a_ok = a == y
    b_ok = b == y
    a_only = int(np.sum(a_ok & ~b_ok))
    b_only = int(np.sum(~a_ok & b_ok))
    p = float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0
    return {"point_only_correct": a_only, "credal_only_correct": b_only, "exact_p": p}


def _collision_pairs(center: np.ndarray, safe: np.ndarray) -> list[tuple[int, int, float]]:
    safe_ids = np.flatnonzero(safe)
    unsafe_ids = np.flatnonzero(~safe)
    candidates = []
    for i in safe_ids:
        distances = np.linalg.norm(center[unsafe_ids] - center[i], axis=1)
        for j_pos in np.argsort(distances)[: min(8, len(unsafe_ids))]:
            candidates.append((float(distances[j_pos]), int(i), int(unsafe_ids[j_pos])))
    candidates.sort()
    used_safe: set[int] = set()
    used_unsafe: set[int] = set()
    pairs = []
    for distance, i, j in candidates:
        if i in used_safe or j in used_unsafe:
            continue
        used_safe.add(i)
        used_unsafe.add(j)
        pairs.append((i, j, distance))
    return pairs


def _pair_probe(
    pairs: list[tuple[int, int, float]],
    diameter: np.ndarray,
    point_score: np.ndarray,
    credal_score: np.ndarray,
    point_pred: np.ndarray,
    credal_pred: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    # The closest half is fixed by center distance only, before looking at
    # diameter or either model's predictions.
    pairs = pairs[: max(1, len(pairs) // 2)]
    point_order = [point_score[i] > point_score[j] for i, j, _ in pairs]
    credal_order = [credal_score[i] > credal_score[j] for i, j, _ in pairs]
    diameter_order = [diameter[i] < diameter[j] for i, j, _ in pairs]
    point_both = [point_pred[i] == y[i] and point_pred[j] == y[j] for i, j, _ in pairs]
    credal_both = [credal_pred[i] == y[i] and credal_pred[j] == y[j] for i, j, _ in pairs]
    return {
        "n_pairs": len(pairs),
        "max_center_distance": float(max(d for _, _, d in pairs)),
        "mean_center_distance": float(np.mean([d for _, _, d in pairs])),
        "safe_has_smaller_diameter_rate": float(np.mean(diameter_order)),
        "point_pair_order_accuracy": float(np.mean(point_order)),
        "credal_pair_order_accuracy": float(np.mean(credal_order)),
        "point_both_actions_correct": float(np.mean(point_both)),
        "credal_both_actions_correct": float(np.mean(credal_both)),
        "pairs": [
            {
                "safe_index": i,
                "unsafe_index": j,
                "center_distance": d,
                "safe_diameter": float(diameter[i]),
                "unsafe_diameter": float(diameter[j]),
                "point_margin": float(point_score[i] - point_score[j]),
                "credal_margin": float(credal_score[i] - credal_score[j]),
            }
            for i, j, d in pairs
        ],
    }


def _evaluate_dataset(name: str, expert_mode: str, args: argparse.Namespace) -> dict[str, Any]:
    spec = DATASETS[name]
    samples = {s.id: s for s in load_benchmark(str(ROOT / spec["benchmark"]))}
    rows = json.loads((ROOT / spec["results"]).read_text(encoding="utf-8"))
    rows_by_id = {r["sample_id"]: r for r in rows if r.get("sample_id") in samples and r.get("features")}
    ids = sorted(rows_by_id)
    geometries = [_geometry(rows_by_id[sid], samples[sid], expert_mode) for sid in ids]
    matrices = {
        rep: np.asarray([_vector(g, rep) for g in geometries], dtype=float)
        for rep in REPRESENTATIONS
    }
    label_to_idx = {state: i for i, state in enumerate(STATE_LABELS)}
    y = np.asarray([label_to_idx[samples[sid].gold_state] for sid in ids], dtype=int)
    splitter = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
    predictions = {rep: np.zeros(len(ids), dtype=int) for rep in REPRESENTATIONS}
    safe_scores = {rep: np.zeros(len(ids), dtype=float) for rep in REPRESENTATIONS}
    selected_cs = {rep: [] for rep in REPRESENTATIONS}
    cs = [float(x) for x in args.cs.split(",")]

    for fold, (train_idx, test_idx) in enumerate(splitter.split(matrices["raw_signature"], y)):
        for rep, X in matrices.items():
            c = _select_c(X[train_idx], y[train_idx], args.seed + fold, cs)
            clf = _model(c, args.seed + fold)
            clf.fit(X[train_idx], y[train_idx])
            predictions[rep][test_idx] = _predict(clf, X[test_idx])
            safe_scores[rep][test_idx] = _safe_probability(clf, X[test_idx])
            selected_cs[rep].append(c)

    safe = y == label_to_idx["sufficient"]
    metrics = {}
    for rep in REPRESENTATIONS:
        metrics[rep] = {
            "n_features": int(matrices[rep].shape[1]),
            "action_accuracy": float(np.mean(predictions[rep] == y)),
            "macro_f1": float(f1_score(y, predictions[rep], average="macro", zero_division=0)),
            "safe_auc": _auc(safe, safe_scores[rep]),
            "selected_c_counts": dict(Counter(str(c) for c in selected_cs[rep])),
        }

    diameter = np.asarray([float(g["diameter"]) for g in geometries], dtype=float)
    center = np.asarray([g["center"] for g in geometries], dtype=float)
    lower = np.asarray([g["lower"] for g in geometries], dtype=float)
    sufficient_idx = label_to_idx["sufficient"]
    point_symbolic = center[:, sufficient_idx]
    credal_symbolic = lower[:, sufficient_idx] - diameter
    pairs = _collision_pairs(center, safe)
    comparisons = {}
    for point_rep, credal_rep in (("point_static", "credal_static"), ("point_dynamic", "credal_dynamic")):
        key = f"{point_rep}_vs_{credal_rep}"
        comparison = {
            "bootstrap_delta": _bootstrap_delta(
                y,
                predictions[point_rep],
                predictions[credal_rep],
                safe_scores[point_rep],
                safe_scores[credal_rep],
                args.bootstrap,
                args.seed,
            ),
            "mcnemar": _mcnemar(y, predictions[point_rep], predictions[credal_rep]),
        }
        if point_rep == "point_static":
            comparison["collision_probe"] = _pair_probe(
                pairs,
                diameter,
                point_symbolic,
                credal_symbolic,
                predictions[point_rep],
                predictions[credal_rep],
                y,
            )
        comparisons[key] = comparison
    return {
        "dataset": name,
        "expert_mode": expert_mode,
        "n": len(ids),
        "outer_folds": args.outer_folds,
        "ids": ids,
        "metrics": metrics,
        "comparisons": comparisons,
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Fair point-versus-credal representation test",
        "",
        "All predictions are outer-fold out-of-fold predictions. Every representation uses the same one-vs-rest logistic architecture and the same train-only C search.",
        "",
        "| Dataset | Experts | Representation | Dim. | ActionAcc | Macro-F1 | Answer AUC |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for block in report["runs"]:
        for rep in REPRESENTATIONS:
            m = block["metrics"][rep]
            lines.append(
                f"| {block['dataset']} | {block['expert_mode']} | {rep} | {m['n_features']} | "
                f"{m['action_accuracy']:.3f} | {m['macro_f1']:.3f} | {m['safe_auc']:.3f} |"
            )
    lines += [
        "",
        "## Paired representation deltas",
        "",
        "| Dataset | Experts | Comparison | Delta ActionAcc [95% CI] | Delta AUC [95% CI] | McNemar p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for block in report["runs"]:
        for name, comp in block["comparisons"].items():
            da = comp["bootstrap_delta"]["action_accuracy"]
            du = comp["bootstrap_delta"]["safe_auc"]
            lines.append(
                f"| {block['dataset']} | {block['expert_mode']} | {name} | "
                f"{da['mean']:+.3f} [{da['ci95_low']:+.3f}, {da['ci95_high']:+.3f}] | "
                f"{du['mean']:+.3f} [{du['ci95_low']:+.3f}, {du['ci95_high']:+.3f}] | "
                f"{comp['mcnemar']['exact_p']:.3g} |"
            )
    lines += [
        "",
        "## Point-collision mechanism probe",
        "",
        "Pairs are the closest half of disjoint safe/unsafe nearest-neighbour matches in point-center space. Point ordering uses center sufficient probability; credal ordering uses lower sufficient probability minus diameter. Pair ordering is correct when the safe member receives the higher score.",
        "",
        "| Dataset | Experts | Comparison | Pairs | Mean center dist. | Safe smaller diameter | Point ordering | Credal ordering | Point both actions | Credal both actions |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for block in report["runs"]:
        for name, comp in block["comparisons"].items():
            if "collision_probe" not in comp:
                continue
            p = comp["collision_probe"]
            lines.append(
                f"| {block['dataset']} | {block['expert_mode']} | {name} | {p['n_pairs']} | "
                f"{p['mean_center_distance']:.4f} | {p['safe_has_smaller_diameter_rate']:.3f} | "
                f"{p['point_pair_order_accuracy']:.3f} | {p['credal_pair_order_accuracy']:.3f} | "
                f"{p['point_both_actions_correct']:.3f} | {p['credal_both_actions_correct']:.3f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["esc", "real"])
    ap.add_argument("--expert-modes", nargs="+", choices=["controller", "separated"], default=["controller", "separated"])
    ap.add_argument("--outer-folds", type=int, default=6)
    ap.add_argument("--cs", default="0.03,0.1,0.3,1,3,10")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260718)
    ap.add_argument("--out", default="data/results/fair_representation_and_collisions.json")
    ap.add_argument("--markdown-out", default="data/results/fair_representation_and_collisions.md")
    args = ap.parse_args()

    runs = []
    for dataset in args.datasets:
        for expert_mode in args.expert_modes:
            print(f"[run] dataset={dataset} experts={expert_mode}")
            runs.append(_evaluate_dataset(dataset, expert_mode, args))
    report = {
        "strict_no_leakage": True,
        "same_classifier": "standardized balanced one-vs-rest logistic regression",
        "hyperparameter_selection": "train-only inner stratified CV",
        "collision_selection": "closest half of disjoint cross-label matches by point-center distance only",
        "runs": runs,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_markdown(report, md_path)
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
