"""Offline audit of the pooling assumption behind the diagnostic credal set.

The main point baseline uses the uniform linear pool of the diagnostic
generators.  This audit checks whether the reported hull-feature advantage can
be explained by that particular point pooler.  It compares uniform and
outer-train-learned linear pools, uniform and outer-train-learned logarithmic
pools, hull functionals, the current paper representation, the complete
ordered generator list, and a canonical padded list of hull vertices.

Every downstream representation uses the same fixed balanced logistic
classifier (C=1).  Learned pooling weights minimize multiclass log loss using
only the outer training fold.  Outer folds are grouped by question and labels
are reconstructed from evidence visible at the evaluated retrieval round.
No model or retrieval API calls are made.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.credal_controller import get_extreme_distributions  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import STATE_LABELS, StateFeatures  # noqa: E402


SEEDS = (17, 29, 43, 71, 101)
BACKBONES = (
    ("DeepSeek-V3.2", "data/results/round_aligned/deepseek32_esc_minilm.json"),
    ("DeepSeek-V3", "data/results/round_aligned/deepseek3_esc_minilm.json"),
)
REPRESENTATIONS = (
    "uniform_linear",
    "learned_linear",
    "uniform_log",
    "learned_log",
    "selected_restricted_linear",
    "credal_current",
    "credal_hull",
    "generator_list",
    "hull_vertices",
)
POOL_REPRESENTATIONS = (
    "uniform_linear",
    "learned_linear",
    "uniform_log",
    "learned_log",
)
COMPARISONS = (
    ("learned_linear", "credal_current"),
    ("learned_log", "credal_current"),
    ("learned_linear", "credal_hull"),
    ("learned_log", "credal_hull"),
    ("selected_restricted_linear", "credal_hull"),
    ("hull_vertices", "credal_current"),
    ("generator_list", "credal_current"),
)
EPSILON_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
EPS = 1e-12


def _load_script(filename: str, module_name: str) -> Any:
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAIR = _load_script("36_fair_representation_and_collisions.py", "fair_pooling_audit")
ROUND = _load_script("39_round_aligned_representation_test.py", "round_pooling_audit")
SEMANTICS = _load_script("44_credal_semantics_stress_test.py", "semantic_pooling_audit")


def _load_examples(result_path: str) -> list[dict[str, Any]]:
    benchmark_path = ROOT / "data/benchmark/samples_full.json"
    samples = {sample.id: sample for sample in load_benchmark(str(benchmark_path))}
    rows = json.loads((ROOT / result_path).read_text(encoding="utf-8"))
    examples: list[dict[str, Any]] = []
    for row in rows:
        sample_id = row.get("sample_id")
        if sample_id not in samples:
            continue
        sample = samples[sample_id]
        seen: set[str] = set()
        previous_features: StateFeatures | None = None
        for round_data in row.get("rounds") or []:
            feature_data = round_data.get("features")
            if not feature_data:
                continue
            seen.update(round_data.get("new_doc_ids") or [])
            current_features = StateFeatures(**feature_data)
            current_views = get_extreme_distributions(
                current_features,
                time_sensitive=is_time_sensitive(sample.question),
                expert_mode="separated",
            )
            if previous_features is None:
                previous_views = current_views.copy()
                has_previous = 0.0
            else:
                previous_views = get_extreme_distributions(
                    previous_features,
                    time_sensitive=is_time_sensitive(sample.question),
                    expert_mode="separated",
                )
                has_previous = 1.0
            examples.append(
                {
                    "sample_id": sample_id,
                    "round_idx": int(round_data.get("round_idx", len(examples))),
                    "oracle_state": ROUND._oracle_state(sample, seen),
                    "views": current_views,
                    "previous_views": previous_views,
                    "has_previous": has_previous,
                }
            )
            previous_features = current_features
    if not examples:
        raise ValueError(f"no round examples reconstructed from {result_path}")
    return examples


def _linear_pool(views: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.einsum("...gs,g->...s", views, weights)


def _log_pool(views: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = np.einsum("...gs,g->...s", np.log(np.clip(views, EPS, 1.0)), weights)
    logits -= logsumexp(logits, axis=-1, keepdims=True)
    return np.exp(logits)


def _pool(views: np.ndarray, weights: np.ndarray, operator: str) -> np.ndarray:
    if operator == "linear":
        return _linear_pool(views, weights)
    if operator == "log":
        return _log_pool(views, weights)
    raise ValueError(operator)


def _fit_weights(views: np.ndarray, labels: np.ndarray, operator: str) -> np.ndarray:
    """Fit one global reliability vector on a training fold only."""

    n_views = views.shape[1]
    initial = np.full(n_views, 1.0 / n_views, dtype=float)
    row_idx = np.arange(len(labels))
    log_views = np.log(np.clip(views, EPS, 1.0))

    if operator == "linear":
        chosen = views[row_idx, :, labels]

        def objective(weights: np.ndarray) -> float:
            probability = np.clip(chosen @ weights, EPS, 1.0)
            return -float(np.mean(np.log(probability)))

        def gradient(weights: np.ndarray) -> np.ndarray:
            probability = np.clip(chosen @ weights, EPS, 1.0)
            return -np.mean(chosen / probability[:, None], axis=0)

    elif operator == "log":
        chosen_logs = log_views[row_idx, :, labels]

        def objective(weights: np.ndarray) -> float:
            logits = np.einsum("ngs,g->ns", log_views, weights)
            return float(np.mean(logsumexp(logits, axis=1) - chosen_logs @ weights))

        def gradient(weights: np.ndarray) -> np.ndarray:
            logits = np.einsum("ngs,g->ns", log_views, weights)
            probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            expected_logs = np.einsum("ns,ngs->ng", probabilities, log_views)
            return np.mean(expected_logs - chosen_logs, axis=0)

    else:
        raise ValueError(operator)

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_views,
        constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        options={"ftol": 1e-11, "maxiter": 1000},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        warnings.warn(f"{operator} pooling optimization failed: {result.message}; using uniform weights")
        return initial
    weights = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
    total = float(weights.sum())
    return initial if total <= 0.0 else weights / total


def _diameter(views: np.ndarray) -> float:
    return max(
        (
            0.5 * float(np.abs(views[i] - views[j]).sum())
            for i in range(len(views))
            for j in range(i + 1, len(views))
        ),
        default=0.0,
    )


def _restricted_hull_vector(
    views: np.ndarray,
    weights: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Functionals of K_epsilon induced by a contracted simplex of weights.

    W_epsilon = (1-epsilon) * weights + epsilon * Delta.  Its image under
    linear pooling is a homothetic copy of the full generator hull centered at
    the learned pool.  Epsilon=0 is a singleton and epsilon=1 is the full hull.
    """

    pooled = _linear_pool(views, weights)
    lower = (1.0 - epsilon) * pooled + epsilon * views.min(axis=-2)
    upper = (1.0 - epsilon) * pooled + epsilon * views.max(axis=-2)
    if views.ndim == 2:
        diameter = epsilon * _diameter(views)
        return np.concatenate([lower, upper, [diameter]])
    diameters = np.asarray([epsilon * _diameter(row) for row in views], dtype=float)
    return np.concatenate([lower, upper, diameters[:, None]], axis=1)


def _select_epsilon(
    views: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> float:
    """Select set width inside an outer training fold with grouped CV."""

    group_counts = [len(np.unique(groups[labels == cls])) for cls in np.unique(labels)]
    n_splits = min(4, min(group_counts))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(views, labels, groups))
    best: tuple[float, float, float] | None = None
    for epsilon in EPSILON_GRID:
        scores = []
        for inner_fold, (train_idx, valid_idx) in enumerate(splits):
            weights = _fit_weights(views[train_idx], labels[train_idx], "linear")
            matrix = _restricted_hull_vector(views, weights, epsilon)
            classifier = FAIR._model(1.0, seed + inner_fold)
            classifier.fit(matrix[train_idx], labels[train_idx])
            scores.append(
                f1_score(
                    labels[valid_idx],
                    FAIR._predict(classifier, matrix[valid_idx]),
                    average="macro",
                    zero_division=0,
                )
            )
        # Prefer the narrower set only on an exact CV tie.
        candidate = (float(np.mean(scores)), -epsilon, epsilon)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return float(best[2])


def _fixed_vector(views: np.ndarray, representation: str) -> np.ndarray:
    mean = views.mean(axis=0)
    lower = views.min(axis=0)
    upper = views.max(axis=0)
    diameter = _diameter(views)
    if representation == "uniform_linear":
        return mean
    if representation == "uniform_log":
        return _log_pool(views, np.full(len(views), 1.0 / len(views)))
    if representation == "credal_current":
        return np.concatenate([mean, lower, upper, [diameter]])
    if representation == "credal_hull":
        return np.concatenate([lower, upper, [diameter]])
    if representation == "generator_list":
        return views.reshape(-1)
    if representation == "hull_vertices":
        return SEMANTICS._sorted_padded(SEMANTICS._hull_vertices(views))
    raise ValueError(representation)


def _bootstrap_delta(
    labels: np.ndarray,
    groups: np.ndarray,
    baseline_pred: np.ndarray,
    target_pred: np.ndarray,
    baseline_score: np.ndarray,
    target_score: np.ndarray,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    safe = labels == tuple(STATE_LABELS).index("sufficient")
    accuracy: list[float] = []
    auc: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([by_group[group] for group in sampled])
        accuracy.append(
            float(
                np.mean(target_pred[indices] == labels[indices])
                - np.mean(baseline_pred[indices] == labels[indices])
            )
        )
        if len(np.unique(safe[indices])) == 2:
            auc.append(
                float(
                    FAIR._auc(safe[indices], target_score[indices])
                    - FAIR._auc(safe[indices], baseline_score[indices])
                )
            )

    def summarize(values: list[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=float)
        return {
            "mean": float(array.mean()),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
            "probability_positive": float(np.mean(array > 0.0)),
        }

    return {"action_accuracy": summarize(accuracy), "answer_auc": summarize(auc)}


def _evaluate(
    backbone: str,
    result_path: str,
    seed: int,
    outer_folds: int,
    bootstrap: int,
) -> dict[str, Any]:
    examples = _load_examples(result_path)
    views = np.asarray([example["views"] for example in examples], dtype=float)
    labels = np.asarray(
        [tuple(STATE_LABELS).index(example["oracle_state"]) for example in examples], dtype=int
    )
    groups = np.asarray([example["sample_id"] for example in examples])
    fixed = {
        representation: np.asarray(
            [_fixed_vector(example["views"], representation) for example in examples], dtype=float
        )
        for representation in REPRESENTATIONS
        if representation
        not in ("learned_linear", "learned_log", "selected_restricted_linear")
    }
    predictions = {
        representation: np.zeros(len(examples), dtype=int) for representation in REPRESENTATIONS
    }
    answer_scores = {
        representation: np.zeros(len(examples), dtype=float) for representation in REPRESENTATIONS
    }
    direct_pool_predictions = {
        representation: np.zeros(len(examples), dtype=int) for representation in POOL_REPRESENTATIONS
    }
    direct_pool_scores = {
        representation: np.zeros(len(examples), dtype=float) for representation in POOL_REPRESENTATIONS
    }
    direct_pool_nll = {
        representation: np.zeros(len(examples), dtype=float) for representation in POOL_REPRESENTATIONS
    }
    learned_weights: dict[str, list[list[float]]] = {"linear": [], "log": []}
    selected_epsilons: list[float] = []
    splitter = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    safe_index = tuple(STATE_LABELS).index("sufficient")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(views, labels, groups)):
            fold_matrices = dict(fixed)
            weights_by_name = {
                "uniform_linear": np.full(views.shape[1], 1.0 / views.shape[1]),
                "uniform_log": np.full(views.shape[1], 1.0 / views.shape[1]),
                "learned_linear": _fit_weights(views[train_idx], labels[train_idx], "linear"),
                "learned_log": _fit_weights(views[train_idx], labels[train_idx], "log"),
            }
            learned_weights["linear"].append(weights_by_name["learned_linear"].tolist())
            learned_weights["log"].append(weights_by_name["learned_log"].tolist())
            fold_matrices["learned_linear"] = _linear_pool(
                views, weights_by_name["learned_linear"]
            )
            fold_matrices["learned_log"] = _log_pool(views, weights_by_name["learned_log"])
            selected_epsilon = _select_epsilon(
                views[train_idx], labels[train_idx], groups[train_idx], seed + fold
            )
            selected_epsilons.append(selected_epsilon)
            fold_matrices["selected_restricted_linear"] = _restricted_hull_vector(
                views, weights_by_name["learned_linear"], selected_epsilon
            )

            for representation in REPRESENTATIONS:
                matrix = fold_matrices[representation]
                classifier = FAIR._model(1.0, seed + fold)
                classifier.fit(matrix[train_idx], labels[train_idx])
                predictions[representation][test_idx] = FAIR._predict(
                    classifier, matrix[test_idx]
                )
                answer_scores[representation][test_idx] = FAIR._safe_probability(
                    classifier, matrix[test_idx]
                )

            for representation in POOL_REPRESENTATIONS:
                operator = "log" if representation.endswith("log") else "linear"
                pooled = _pool(views[test_idx], weights_by_name[representation], operator)
                direct_pool_predictions[representation][test_idx] = np.argmax(pooled, axis=1)
                direct_pool_scores[representation][test_idx] = pooled[:, safe_index]
                direct_pool_nll[representation][test_idx] = -np.log(
                    np.clip(pooled[np.arange(len(test_idx)), labels[test_idx]], EPS, 1.0)
                )

    safe = labels == safe_index
    metrics: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        metrics[representation] = {
            "dimensions": int(
                fixed[representation].shape[1]
                if representation in fixed
                else (
                    2 * len(STATE_LABELS) + 1
                    if representation == "selected_restricted_linear"
                    else len(STATE_LABELS)
                )
            ),
            "action_accuracy": float(np.mean(predictions[representation] == labels)),
            "macro_f1": float(
                f1_score(labels, predictions[representation], average="macro", zero_division=0)
            ),
            "answer_auc": FAIR._auc(safe, answer_scores[representation]),
        }
        if representation in POOL_REPRESENTATIONS:
            metrics[representation]["direct_pool_action_accuracy"] = float(
                np.mean(direct_pool_predictions[representation] == labels)
            )
            metrics[representation]["direct_pool_macro_f1"] = float(
                f1_score(
                    labels,
                    direct_pool_predictions[representation],
                    average="macro",
                    zero_division=0,
                )
            )
            metrics[representation]["direct_pool_answer_auc"] = FAIR._auc(
                safe, direct_pool_scores[representation]
            )
            metrics[representation]["direct_pool_nll"] = float(
                np.mean(direct_pool_nll[representation])
            )

    comparisons = {}
    for baseline, target in COMPARISONS:
        comparisons[f"{baseline}_vs_{target}"] = _bootstrap_delta(
            labels,
            groups,
            predictions[baseline],
            predictions[target],
            answer_scores[baseline],
            answer_scores[target],
            seed,
            bootstrap,
        )
    return {
        "backbone": backbone,
        "seed": seed,
        "n_rounds": len(examples),
        "n_samples": int(len(np.unique(groups))),
        "state_counts": dict(Counter(example["oracle_state"] for example in examples)),
        "metrics": metrics,
        "learned_weights": learned_weights,
        "selected_epsilons": selected_epsilons,
        "comparisons": comparisons,
    }


def _fmt(values: np.ndarray) -> str:
    return f"{values.mean():.3f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Pooling-semantics audit",
        "",
        "All representations use the same fixed balanced logistic classifier (C=1). Learned global pooling weights are fitted only on each outer training fold; outer folds are grouped by question.",
        "",
        "| Backbone | Representation | Dim | ActionAcc | Macro-F1 | Answer AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for backbone, _ in BACKBONES:
        subset = [run for run in report["runs"] if run["backbone"] == backbone]
        for representation in REPRESENTATIONS:
            dims = subset[0]["metrics"][representation]["dimensions"]
            action = np.asarray(
                [run["metrics"][representation]["action_accuracy"] for run in subset]
            )
            macro = np.asarray([run["metrics"][representation]["macro_f1"] for run in subset])
            auc = np.asarray([run["metrics"][representation]["answer_auc"] for run in subset])
            lines.append(
                f"| {backbone} | {representation} | {dims} | {_fmt(action)} | {_fmt(macro)} | {_fmt(auc)} |"
            )

    lines += [
        "",
        "## Credal deltas under grouped trajectory bootstrap",
        "",
        "A delta is target minus baseline. `Positive / significant` counts split seeds with positive point estimates / 95% bootstrap intervals above zero.",
        "",
        "| Backbone | Comparison | Mean ActionAcc delta | Positive / significant | Mean AUC delta |",
        "|---|---|---:|---:|---:|",
    ]
    for backbone, _ in BACKBONES:
        subset = [run for run in report["runs"] if run["backbone"] == backbone]
        for baseline, target in COMPARISONS:
            key = f"{baseline}_vs_{target}"
            action = np.asarray(
                [run["comparisons"][key]["action_accuracy"]["mean"] for run in subset]
            )
            auc = np.asarray([run["comparisons"][key]["answer_auc"]["mean"] for run in subset])
            positive = sum(value > 0.0 for value in action)
            significant = sum(
                run["comparisons"][key]["action_accuracy"]["ci95_low"] > 0.0
                for run in subset
            )
            lines.append(
                f"| {backbone} | {baseline} -> {target} | {action.mean():+.3f} | "
                f"{positive}/5 / {significant}/5 | {auc.mean():+.3f} |"
            )

    lines += [
        "",
        "## Direct pooled-distribution diagnostics",
        "",
        "These figures use the pooled distribution directly, before the common downstream classifier.",
        "",
        "| Backbone | Pool | ActionAcc | Macro-F1 | Answer AUC | NLL |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for backbone, _ in BACKBONES:
        subset = [run for run in report["runs"] if run["backbone"] == backbone]
        for representation in POOL_REPRESENTATIONS:
            values = {
                key: np.asarray([run["metrics"][representation][key] for run in subset])
                for key in (
                    "direct_pool_action_accuracy",
                    "direct_pool_macro_f1",
                    "direct_pool_answer_auc",
                    "direct_pool_nll",
                )
            }
            lines.append(
                f"| {backbone} | {representation} | "
                f"{_fmt(values['direct_pool_action_accuracy'])} | "
                f"{_fmt(values['direct_pool_macro_f1'])} | "
                f"{_fmt(values['direct_pool_answer_auc'])} | "
                f"{_fmt(values['direct_pool_nll'])} |"
            )

    role_names = ("sufficiency", "missingness", "conflict", "ambiguity", "freshness", "exhaustion")
    lines += ["", "## Learned global weights", ""]
    for backbone, _ in BACKBONES:
        subset = [run for run in report["runs"] if run["backbone"] == backbone]
        for operator in ("linear", "log"):
            weights = np.asarray(
                [fold for run in subset for fold in run["learned_weights"][operator]], dtype=float
            )
            formatted = ", ".join(
                f"{name}={mean:.3f}" for name, mean in zip(role_names, weights.mean(axis=0))
            )
            lines.append(f"- {backbone} / {operator}: {formatted}")
    lines += ["", "## Train-selected restricted-set widths", ""]
    for backbone, _ in BACKBONES:
        subset = [run for run in report["runs"] if run["backbone"] == backbone]
        counts = Counter(
            str(epsilon) for run in subset for epsilon in run["selected_epsilons"]
        )
        lines.append(
            f"- {backbone}: "
            + ", ".join(f"epsilon={value}: {count}" for value, count in sorted(counts.items()))
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-folds", type=int, default=6)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--out", default="data/results/round_aligned/pooling_semantics_audit.json"
    )
    parser.add_argument(
        "--markdown-out", default="data/results/round_aligned/pooling_semantics_audit.md"
    )
    args = parser.parse_args()
    runs = []
    for backbone, result_path in BACKBONES:
        for seed in SEEDS:
            print(f"[run] {backbone} seed={seed}", flush=True)
            runs.append(
                _evaluate(backbone, result_path, seed, args.outer_folds, args.bootstrap)
            )
    report = {
        "strict_no_leakage": True,
        "temporal_alignment": "state reconstructed after each retrieval round",
        "pool_weight_fit": "outer-training multiclass log-loss minimization over the simplex",
        "restricted_weight_sets": "grouped-inner-CV selection over W_epsilon=(1-epsilon)w_hat+epsilon*simplex",
        "downstream_model": "fixed StandardScaler + balanced logistic regression, C=1",
        "representations": list(REPRESENTATIONS),
        "runs": runs,
    }
    output_path = ROOT / args.out
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = ROOT / args.markdown_out
    _write_markdown(report, markdown_path)
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
