"""Test whether credal gains come from convex-set semantics.

The experiment uses independently elicited expert state-score distributions and compares the
complete padded expert set, a canonical set of all convex-hull vertices,
generic set moments, a point mean, the mean-augmented hybrid coordinates, and
hull-only coordinates.

Training includes the same redundant-view augmentation for every
representation. At test time, duplicate experts and convex mixtures of
existing experts are added. These operations leave the convex hull unchanged,
so a hull-semantic representation is exactly invariant without learning that
invariance from labels.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.optimize import linprog, nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark
from oesc_rag.types import STATE_LABELS


REPRESENTATIONS = (
    "point_mean",
    "set_moments",
    "full_set",
    "hull_vertices",
    "credal_current",
    "credal_hull",
)
REGIMES = ("canonical", "duplicate", "interior", "redundant")
SEEDS = (17, 29, 43, 71, 101)
MAX_VIEWS = 8


def _tv_diameter(views: np.ndarray) -> float:
    return max(
        (
            0.5 * float(np.abs(views[i] - views[j]).sum())
            for i in range(len(views))
            for j in range(i + 1, len(views))
        ),
        default=0.0,
    )


def _sorted_padded(views: np.ndarray) -> np.ndarray:
    ordered = np.asarray(sorted(views.tolist(), key=tuple), dtype=float)
    if len(ordered) > MAX_VIEWS:
        raise ValueError(f"received {len(ordered)} views; MAX_VIEWS={MAX_VIEWS}")
    padded = np.zeros((MAX_VIEWS, ordered.shape[1]), dtype=float)
    mask = np.zeros(MAX_VIEWS, dtype=float)
    padded[: len(ordered)] = ordered
    mask[: len(ordered)] = 1.0
    return np.concatenate([padded.reshape(-1), mask])


def _unique_rows(views: np.ndarray, atol: float = 1e-10) -> np.ndarray:
    unique: list[np.ndarray] = []
    for row in views:
        if not any(np.allclose(row, kept, atol=atol, rtol=0.0) for kept in unique):
            unique.append(np.asarray(row, dtype=float))
    return np.asarray(unique, dtype=float)


def _hull_vertices(views: np.ndarray, atol: float = 1e-9) -> np.ndarray:
    """Return a canonical generator set containing only extreme points."""

    unique = _unique_rows(views)
    if len(unique) <= 2:
        return unique
    extreme = []
    for index, point in enumerate(unique):
        others = np.delete(unique, index, axis=0)
        system = np.vstack([others.T, np.ones(len(others), dtype=float)])
        target = np.concatenate([point, [1.0]])
        try:
            _, residual = nnls(system, target, maxiter=2000)
        except RuntimeError:
            feasible = linprog(
                np.zeros(len(others), dtype=float),
                A_eq=system,
                b_eq=target,
                bounds=(0.0, None),
                method="highs",
            ).success
            residual = 0.0 if feasible else float("inf")
        if residual > atol:
            extreme.append(point)
    if not extreme:
        raise ValueError("convex-hull vertex extraction removed every view")
    return np.asarray(extreme, dtype=float)


def _vector(views: np.ndarray, representation: str) -> np.ndarray:
    mean = views.mean(axis=0)
    lower = views.min(axis=0)
    upper = views.max(axis=0)
    diameter = _tv_diameter(views)
    if representation == "point_mean":
        return mean
    if representation == "set_moments":
        return np.concatenate([mean, views.std(axis=0), lower, upper])
    if representation == "full_set":
        return _sorted_padded(views)
    if representation == "hull_vertices":
        return _sorted_padded(_hull_vertices(views))
    if representation == "credal_current":
        return np.concatenate([mean, lower, upper, [diameter]])
    if representation == "credal_hull":
        return np.concatenate([lower, upper, [diameter]])
    raise ValueError(representation)


def _variant(views: np.ndarray, regime: str, seed: int) -> np.ndarray:
    if regime == "canonical":
        return views.copy()
    rng = np.random.default_rng(seed)
    n_views = len(views)
    duplicate = views[int(rng.integers(0, n_views))].copy()
    i, j = rng.choice(n_views, size=2, replace=False)
    alpha = float(rng.uniform(0.2, 0.8))
    interior = alpha * views[int(i)] + (1.0 - alpha) * views[int(j)]
    if regime == "duplicate":
        return np.vstack([views, duplicate])
    if regime == "interior":
        return np.vstack([views, interior])
    if regime == "redundant":
        return np.vstack([views, duplicate, interior])
    raise ValueError(regime)


def _load(
    benchmark_path: Path,
    posterior_paths: list[Path],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    samples = {sample.id: sample for sample in load_benchmark(str(benchmark_path))}
    records = []
    for posterior_path in posterior_paths:
        records.extend(json.loads(posterior_path.read_text(encoding="utf-8")))
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        sample_id = record.get("sample_id")
        if sample_id in samples and not record.get("error"):
            by_id[sample_id].append(record)
    expected = max(Counter(len(rows) for rows in by_id.values()), default=0)
    ids = sorted(sample_id for sample_id, rows in by_id.items() if len(rows) == expected)
    if expected < 2 or not ids:
        raise ValueError("no complete multi-view samples")

    views = []
    for sample_id in ids:
        ordered = sorted(
            by_id[sample_id],
            key=lambda row: (str(row.get("model", "")), str(row.get("expert", ""))),
        )
        views.append(
            np.asarray(
                [
                    [float(row["probabilities"][state]) for state in STATE_LABELS]
                    for row in ordered
                ],
                dtype=float,
            )
        )
    label_to_idx = {state: idx for idx, state in enumerate(STATE_LABELS)}
    labels = np.asarray(
        [label_to_idx[samples[sample_id].gold_state] for sample_id in ids],
        dtype=int,
    )
    groups = np.asarray(
        [
            sample_id.rsplit("__r", 1)[0] if "__r" in sample_id else sample_id
            for sample_id in ids
        ]
    )
    return views, labels, groups


def _builders(seed: int) -> list[tuple[str, Callable[[], Any]]]:
    builders: list[tuple[str, Callable[[], Any]]] = []
    for c_value in (0.1, 1.0, 10.0):
        builders.append(
            (
                f"logit:C={c_value}",
                lambda c_value=c_value: make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=seed,
                        solver="liblinear",
                    ),
                ),
            )
        )
    for c_value in (0.3, 3.0, 30.0):
        for gamma_value in ("scale", 0.3):
            builders.append(
                (
                    f"rbf:C={c_value},gamma={gamma_value}",
                    lambda c_value=c_value, gamma_value=gamma_value: make_pipeline(
                        StandardScaler(),
                        SVC(
                            C=c_value,
                            gamma=gamma_value,
                            kernel="rbf",
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                )
            )
    return builders


def _augmented(
    views: list[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    indices: np.ndarray,
    representation: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vectors = []
    augmented_labels = []
    augmented_groups = []
    for index in indices:
        for regime_idx, regime in enumerate(REGIMES):
            changed = _variant(
                views[int(index)],
                regime,
                seed + int(index) * 101 + regime_idx,
            )
            vectors.append(_vector(changed, representation))
            augmented_labels.append(labels[int(index)])
            augmented_groups.append(groups[int(index)])
    return (
        np.asarray(vectors),
        np.asarray(augmented_labels),
        np.asarray(augmented_groups),
    )


def _select_model(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[str, Callable[[], Any]]:
    group_counts = [len(np.unique(groups[labels == cls])) for cls in np.unique(labels)]
    n_splits = min(4, min(group_counts))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    splits = list(splitter.split(features, labels, groups))
    best: tuple[float, str, Callable[[], Any]] | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for name, builder in _builders(seed):
            scores = []
            for train_idx, valid_idx in splits:
                model = builder()
                model.fit(features[train_idx], labels[train_idx])
                scores.append(
                    f1_score(
                        labels[valid_idx],
                        model.predict(features[valid_idx]),
                        average="macro",
                        zero_division=0,
                    )
                )
            candidate = (float(np.mean(scores)), name, builder)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    assert best is not None
    return best[1], best[2]


def _bootstrap_delta(
    labels: np.ndarray,
    full_set: np.ndarray,
    credal_hull: np.ndarray,
    groups: np.ndarray,
    seed: int,
    n_boot: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    by_group = {
        group: np.flatnonzero(groups == group)
        for group in unique_groups
    }
    deltas = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )
        indices = np.concatenate(
            [by_group[group] for group in sampled_groups]
        )
        deltas.append(
            float(
                np.mean(credal_hull[indices] == labels[indices])
                - np.mean(full_set[indices] == labels[indices])
            )
        )
    values = np.asarray(deltas)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "probability_positive": float(np.mean(values > 0)),
    }


def _bootstrap_indicator_delta(
    full_set_correct: np.ndarray,
    credal_hull_correct: np.ndarray,
    groups: np.ndarray,
    seed: int,
    n_boot: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    by_group = {
        group: np.flatnonzero(groups == group)
        for group in unique_groups
    }
    deltas = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )
        indices = np.concatenate(
            [by_group[group] for group in sampled_groups]
        )
        deltas.append(
            float(
                credal_hull_correct[indices].mean()
                - full_set_correct[indices].mean()
            )
        )
    values = np.asarray(deltas)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "probability_positive": float(np.mean(values > 0)),
    }


def _run_seed(
    views: list[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    predictions = {
        representation: {
            regime: np.zeros(len(labels), dtype=int)
            for regime in REGIMES
        }
        for representation in REPRESENTATIONS
    }
    selected = {representation: [] for representation in REPRESENTATIONS}
    outer = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for fold, (train_idx, test_idx) in enumerate(
            outer.split(np.zeros(len(labels)), labels, groups)
        ):
            for representation in REPRESENTATIONS:
                train_x, train_y, train_groups = _augmented(
                    views,
                    labels,
                    groups,
                    train_idx,
                    representation,
                    seed + fold * 1009,
                )
                name, builder = _select_model(
                    train_x,
                    train_y,
                    train_groups,
                    seed + fold * 1009,
                )
                model = builder()
                model.fit(train_x, train_y)
                selected[representation].append(name)
                for regime_idx, regime in enumerate(REGIMES):
                    test_x = np.asarray(
                        [
                            _vector(
                                _variant(
                                    views[int(index)],
                                    regime,
                                    seed
                                    + fold * 1009
                                    + int(index) * 101
                                    + regime_idx,
                                ),
                                representation,
                            )
                            for index in test_idx
                        ]
                    )
                    predictions[representation][regime][test_idx] = model.predict(test_x)

    metrics: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        canonical = predictions[representation]["canonical"]
        regime_metrics: dict[str, Any] = {}
        correct_matrix = []
        for regime in REGIMES:
            predicted = predictions[representation][regime]
            correct_matrix.append(predicted == labels)
            regime_metrics[regime] = {
                "action_accuracy": float(np.mean(predicted == labels)),
                "macro_f1": float(
                    f1_score(
                        labels,
                        predicted,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "prediction_consistency": float(np.mean(predicted == canonical)),
            }
        regime_metrics["worst_case_accuracy"] = float(
            np.mean(np.all(np.vstack(correct_matrix), axis=0))
        )
        metrics[representation] = {
            "regimes": regime_metrics,
            "selected_models": dict(Counter(selected[representation])),
        }

    comparisons = {}
    vertex_comparisons = {}
    for regime in REGIMES:
        comparisons[regime] = _bootstrap_delta(
            labels,
            predictions["full_set"][regime],
            predictions["credal_hull"][regime],
            groups,
            seed + 7001,
            n_boot,
        )
        vertex_comparisons[regime] = _bootstrap_delta(
            labels,
            predictions["hull_vertices"][regime],
            predictions["credal_hull"][regime],
            groups,
            seed + 8001,
            n_boot,
        )
    full_set_worst = np.all(
        np.vstack(
            [
                predictions["full_set"][regime] == labels
                for regime in REGIMES
            ]
        ),
        axis=0,
    )
    credal_hull_worst = np.all(
        np.vstack(
            [
                predictions["credal_hull"][regime] == labels
                for regime in REGIMES
            ]
        ),
        axis=0,
    )
    hull_vertices_worst = np.all(
        np.vstack(
            [
                predictions["hull_vertices"][regime] == labels
                for regime in REGIMES
            ]
        ),
        axis=0,
    )
    comparisons["worst_case"] = _bootstrap_indicator_delta(
        full_set_worst,
        credal_hull_worst,
        groups,
        seed + 9001,
        n_boot,
    )
    vertex_comparisons["worst_case"] = _bootstrap_indicator_delta(
        hull_vertices_worst,
        credal_hull_worst,
        groups,
        seed + 10001,
        n_boot,
    )
    return {
        "seed": seed,
        "metrics": metrics,
        "credal_hull_vs_full_set": comparisons,
        "credal_hull_vs_hull_vertices": vertex_comparisons,
    }


def _invariance_audit(views: list[np.ndarray]) -> dict[str, float]:
    maximum = {representation: 0.0 for representation in REPRESENTATIONS}
    for index, matrix in enumerate(views):
        base = {
            representation: _vector(matrix, representation)
            for representation in REPRESENTATIONS
        }
        for regime_idx, regime in enumerate(("duplicate", "interior", "redundant")):
            changed = _variant(matrix, regime, 9001 + index * 101 + regime_idx)
            for representation in REPRESENTATIONS:
                difference = float(
                    np.max(
                        np.abs(
                            _vector(changed, representation)
                            - base[representation]
                        )
                    )
                )
                maximum[representation] = max(
                    maximum[representation],
                    difference,
                )
    return maximum


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Credal semantic invariance stress test",
        "",
        "Duplicate experts and convex mixtures are redundant generators: they do not change the convex hull.",
        "All representations receive identical grouped folds, train-only model selection, and redundant-view augmentation.",
        "",
        "## Exact representation change under hull-preserving transformations",
        "",
        "| Representation | Maximum absolute feature change |",
        "|---|---:|",
    ]
    for representation in REPRESENTATIONS:
        lines.append(
            f"| {representation} | "
            f"{report['invariance_max_abs_change'][representation]:.6g} |"
        )
    lines += [
        "",
        "## Mean held-out performance over split seeds",
        "",
        "| Representation | Canonical | Duplicate | Interior | Redundant | Worst-case | Redundant consistency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for representation in REPRESENTATIONS:
        def accuracy(regime: str) -> np.ndarray:
            return np.asarray(
                [
                    run["metrics"][representation]["regimes"][regime][
                        "action_accuracy"
                    ]
                    for run in report["runs"]
                ]
            )

        canonical = accuracy("canonical")
        duplicate = accuracy("duplicate")
        interior = accuracy("interior")
        redundant = accuracy("redundant")
        worst = np.asarray(
            [
                run["metrics"][representation]["regimes"][
                    "worst_case_accuracy"
                ]
                for run in report["runs"]
            ]
        )
        consistency = np.asarray(
            [
                run["metrics"][representation]["regimes"]["redundant"][
                    "prediction_consistency"
                ]
                for run in report["runs"]
            ]
        )
        lines.append(
            f"| {representation} | {canonical.mean():.3f} | "
            f"{duplicate.mean():.3f} | {interior.mean():.3f} | "
            f"{redundant.mean():.3f} | {worst.mean():.3f} | "
            f"{consistency.mean():.3f} |"
        )
    lines += [
        "",
        "## Credal-hull delta over the complete padded set",
        "",
        "| Regime | Mean delta across seeds | Positive / significant seeds |",
        "|---|---:|---:|",
    ]
    for regime in (*REGIMES, "worst_case"):
        deltas = np.asarray(
            [
                run["credal_hull_vs_full_set"][regime]["mean"]
                for run in report["runs"]
            ]
        )
        positive = sum(delta > 0 for delta in deltas)
        significant = sum(
            run["credal_hull_vs_full_set"][regime]["ci95_low"] > 0
            for run in report["runs"]
        )
        lines.append(
            f"| {regime} | {deltas.mean():+.3f} | "
            f"{positive}/{len(deltas)} / {significant}/{len(deltas)} |"
        )
    lines += [
        "",
        "## Credal-hull delta over the complete hull-vertex set",
        "",
        "| Regime | Mean delta across seeds | Positive / significant seeds |",
        "|---|---:|---:|",
    ]
    for regime in (*REGIMES, "worst_case"):
        deltas = np.asarray(
            [
                run["credal_hull_vs_hull_vertices"][regime]["mean"]
                for run in report["runs"]
            ]
        )
        positive = sum(delta > 0 for delta in deltas)
        significant = sum(
            run["credal_hull_vs_hull_vertices"][regime]["ci95_low"] > 0
            for run in report["runs"]
        )
        lines.append(
            f"| {regime} | {deltas.mean():+.3f} | "
            f"{positive}/{len(deltas)} / {significant}/{len(deltas)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        default="data/benchmark/round_aligned_deepseek32_esc.json",
    )
    parser.add_argument(
        "--posteriors",
        default=(
            "data/results/independent_experts/"
            "deepseek32_sixroles_esc_rounds.json"
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--out",
        default=(
            "data/results/independent_experts/"
            "credal_semantics_stress.json"
        ),
    )
    parser.add_argument(
        "--markdown-out",
        default=(
            "data/results/independent_experts/"
            "credal_semantics_stress.md"
        ),
    )
    args = parser.parse_args()

    views, labels, groups = _load(
        ROOT / args.benchmark,
        [
            ROOT / value.strip()
            for value in args.posteriors.split(";")
            if value.strip()
        ],
    )
    runs = []
    for seed in SEEDS:
        print(f"[run] seed={seed}", flush=True)
        runs.append(
            _run_seed(
                views,
                labels,
                groups,
                seed,
                args.bootstrap,
            )
        )
    report = {
        "benchmark": args.benchmark,
        "posteriors": args.posteriors,
        "n": len(labels),
        "n_groups": int(len(np.unique(groups))),
        "n_experts": int(len(views[0])),
        "transformations": (
            "duplicate and convex-mixture generators preserve the convex hull"
        ),
        "invariance_max_abs_change": _invariance_audit(views),
        "runs": runs,
    }
    out_path = ROOT / args.out
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path = ROOT / args.markdown_out
    _write_markdown(report, markdown_path)
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
