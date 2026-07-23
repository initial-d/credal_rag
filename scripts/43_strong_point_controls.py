"""Train-only-selected nonlinear point controls for the credal study.

The point-only family is deliberately stronger than the dimensionality-matched
polynomial sanity control in Table 5.  For every outer grouped fold, inner
grouped CV selects among:

* center/dynamics plus entropy, top probability, and top-two margin;
* complete degree-two polynomial features;
* an RBF-SVM; and
* a small one-hidden-layer MLP.

The selected point family is then compared with the existing linear credal
representation on the untouched outer fold.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43, 71, 101)


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAIR = _load(ROOT / "scripts/36_fair_representation_and_collisions.py", "fair_representation")
ROUND = _load(ROOT / "scripts/39_round_aligned_representation_test.py", "round_representation")
STATE_LABELS = tuple(FAIR.STATE_LABELS)


def _uncertainty(center: np.ndarray) -> np.ndarray:
    clipped = np.clip(center, 1e-12, 1.0)
    ordered = np.sort(center)
    return np.asarray(
        [-float(np.sum(clipped * np.log(clipped))), float(ordered[-1]), float(ordered[-1] - ordered[-2])]
    )


def _matrices(examples: list[dict[str, Any]], form: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    centers = np.asarray([row["geometry"]["center"] for row in examples], dtype=float)
    previous = np.asarray([row["geometry"]["previous_center"] for row in examples], dtype=float)
    has_previous = np.asarray([float(row["geometry"]["has_previous"]) for row in examples])[:, None]
    if form == "static":
        base = centers
        uncertainty = np.asarray([_uncertainty(center) for center in centers])
        credal = np.asarray([FAIR._vector(row["geometry"], "credal_static") for row in examples])
    else:
        base = np.concatenate([centers, previous, centers - previous, has_previous], axis=1)
        current_u = np.asarray([_uncertainty(center) for center in centers])
        previous_u = np.asarray([_uncertainty(center) for center in previous])
        uncertainty = np.concatenate([current_u, previous_u, current_u - previous_u], axis=1)
        credal = np.asarray([FAIR._vector(row["geometry"], "credal_dynamic") for row in examples])
    fullquad = PolynomialFeatures(degree=2, include_bias=False).fit_transform(base)
    return {
        "uncertainty_logit": np.concatenate([base, uncertainty], axis=1),
        "fullquad_logit": fullquad,
        "rbf_svm": base,
        "small_mlp": base,
    }, credal


def _candidate_builders(seed: int) -> list[tuple[str, str, Callable[[], Any]]]:
    candidates: list[tuple[str, str, Callable[[], Any]]] = []
    for family in ("uncertainty_logit", "fullquad_logit"):
        for c in (0.1, 1.0, 10.0):
            candidates.append(
                (
                    family,
                    f"C={c}",
                    lambda family=family, c=c: make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=c,
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=seed,
                            solver="liblinear",
                        ),
                    ),
                )
            )
    for c in (0.3, 3.0, 30.0):
        for gamma in ("scale", 0.3):
            candidates.append(
                (
                    "rbf_svm",
                    f"C={c},gamma={gamma}",
                    lambda c=c, gamma=gamma: make_pipeline(
                        StandardScaler(),
                        SVC(C=c, gamma=gamma, class_weight="balanced", decision_function_shape="ovr"),
                    ),
                )
            )
    for alpha in (0.01, 0.1):
        candidates.append(
            (
                "small_mlp",
                f"alpha={alpha}",
                lambda alpha=alpha: make_pipeline(
                    StandardScaler(),
                    MLPClassifier(
                        hidden_layer_sizes=(16,),
                        alpha=alpha,
                        max_iter=1500,
                        random_state=seed,
                    ),
                ),
            )
        )
    return candidates


def _score(model: Any, X: np.ndarray) -> np.ndarray:
    sufficient = STATE_LABELS.index("sufficient")
    classes = list(model[-1].classes_)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, classes.index(sufficient)]
    values = model.decision_function(X)
    return values[:, classes.index(sufficient)]


def _inner_splits(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    group_counts = [len(np.unique(groups[y == cls])) for cls in np.unique(y)]
    n_splits = min(4, min(group_counts))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(X, y, groups))


def _select_point(
    matrices: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[str, str, Callable[[], Any]]:
    splits = _inner_splits(next(iter(matrices.values())), y, groups, seed)
    best: tuple[float, str, str, Callable[[], Any]] | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for family, params, builder in _candidate_builders(seed):
            X = matrices[family]
            scores = []
            for train_idx, valid_idx in splits:
                model = builder()
                model.fit(X[train_idx], y[train_idx])
                scores.append(f1_score(y[valid_idx], model.predict(X[valid_idx]), average="macro", zero_division=0))
            candidate = (float(np.mean(scores)), family, params, builder)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    assert best is not None
    return best[1], best[2], best[3]


def _group_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    point_pred: np.ndarray,
    credal_pred: np.ndarray,
    point_score: np.ndarray,
    credal_score: np.ndarray,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    safe = y == STATE_LABELS.index("sufficient")
    acc, auc = [], []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([by_group[group] for group in sampled])
        acc.append(float(np.mean(credal_pred[idx] == y[idx]) - np.mean(point_pred[idx] == y[idx])))
        if len(np.unique(safe[idx])) == 2:
            auc.append(float(FAIR._auc(safe[idx], credal_score[idx]) - FAIR._auc(safe[idx], point_score[idx])))

    def summary(values: list[float]) -> dict[str, float]:
        array = np.asarray(values)
        return {
            "mean": float(array.mean()),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
            "probability_positive": float(np.mean(array > 0)),
        }

    return {"action_accuracy": summary(acc), "answer_auc": summary(auc)}


def _evaluate(label: str, result_path: str, form: str, seed: int, n_boot: int) -> dict[str, Any]:
    ROUND.DATASETS["esc"]["results"] = result_path
    examples = ROUND._round_examples("esc", "separated")
    point_matrices, credal_X = _matrices(examples, form)
    label_to_idx = {state: idx for idx, state in enumerate(STATE_LABELS)}
    y = np.asarray([label_to_idx[row["oracle_state"]] for row in examples])
    groups = np.asarray([row["sample_id"] for row in examples])
    safe = y == label_to_idx["sufficient"]

    point_pred = np.zeros(len(y), dtype=int)
    credal_pred = np.zeros(len(y), dtype=int)
    point_score = np.zeros(len(y), dtype=float)
    credal_score = np.zeros(len(y), dtype=float)
    selected = []
    outer = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for fold, (train_idx, test_idx) in enumerate(outer.split(credal_X, y, groups)):
            train_matrices = {name: X[train_idx] for name, X in point_matrices.items()}
            family, params, builder = _select_point(
                train_matrices, y[train_idx], groups[train_idx], seed + fold
            )
            point_model = builder()
            point_model.fit(point_matrices[family][train_idx], y[train_idx])
            point_pred[test_idx] = point_model.predict(point_matrices[family][test_idx])
            point_score[test_idx] = _score(point_model, point_matrices[family][test_idx])
            selected.append(f"{family}:{params}")

            c = FAIR._select_c(
                credal_X[train_idx], y[train_idx], seed + fold, [0.03, 0.1, 0.3, 1.0, 3.0, 10.0], groups[train_idx]
            )
            credal_model = FAIR._model(c, seed + fold)
            credal_model.fit(credal_X[train_idx], y[train_idx])
            credal_pred[test_idx] = credal_model.predict(credal_X[test_idx])
            credal_score[test_idx] = FAIR._safe_probability(credal_model, credal_X[test_idx])

    return {
        "backbone": label,
        "form": form,
        "seed": seed,
        "n_rounds": len(y),
        "point_action_accuracy": float(np.mean(point_pred == y)),
        "credal_action_accuracy": float(np.mean(credal_pred == y)),
        "point_macro_f1": float(f1_score(y, point_pred, average="macro", zero_division=0)),
        "credal_macro_f1": float(f1_score(y, credal_pred, average="macro", zero_division=0)),
        "point_answer_auc": FAIR._auc(safe, point_score),
        "credal_answer_auc": FAIR._auc(safe, credal_score),
        "selected_point_families": dict(Counter(value.split(":", 1)[0] for value in selected)),
        "selected_point_candidates": dict(Counter(selected)),
        "paired": _group_bootstrap(
            y, groups, point_pred, credal_pred, point_score, credal_score, seed, n_boot
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", default="data/results/round_aligned/strong_point_controls.json")
    parser.add_argument("--markdown-out", default="data/results/round_aligned/strong_point_controls.md")
    args = parser.parse_args()
    runs = []
    for label, path in (
        ("DeepSeek-v3.2", "data/results/round_aligned/deepseek32_esc_minilm.json"),
        ("DeepSeek-v3", "data/results/round_aligned/deepseek3_esc_minilm.json"),
    ):
        for form in ("static", "dynamic"):
            for seed in SEEDS:
                print(f"[run] {label} {form} seed={seed}", flush=True)
                runs.append(_evaluate(label, path, form, seed, args.bootstrap))
    report = {
        "selection": "outer-fold train-only family and hyperparameter selection with grouped inner CV",
        "point_families": ["uncertainty_logit", "fullquad_logit", "rbf_svm", "small_mlp"],
        "runs": runs,
    }
    (ROOT / args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Strong point-only controls",
        "",
        "The point family and hyperparameters are selected only inside each outer training fold.",
        "",
        "| Backbone | Form | Point ActionAcc | Credal ActionAcc | Delta mean | Positive / significant seeds | Point AUC | Credal AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("DeepSeek-v3.2", "DeepSeek-v3"):
        for form in ("static", "dynamic"):
            subset = [row for row in runs if row["backbone"] == label and row["form"] == form]
            point_acc = np.asarray([row["point_action_accuracy"] for row in subset])
            credal_acc = np.asarray([row["credal_action_accuracy"] for row in subset])
            point_auc = np.asarray([row["point_answer_auc"] for row in subset])
            credal_auc = np.asarray([row["credal_answer_auc"] for row in subset])
            positive = int(np.sum(credal_acc > point_acc))
            significant = int(np.sum([row["paired"]["action_accuracy"]["ci95_low"] > 0 for row in subset]))
            lines.append(
                f"| {label} | {form} | {point_acc.mean():.3f} | {credal_acc.mean():.3f} | "
                f"{(credal_acc - point_acc).mean():+.3f} | {positive}/5 / {significant}/5 | "
                f"{point_auc.mean():.3f} | {credal_auc.mean():.3f} |"
            )
    families = Counter()
    for row in runs:
        families.update(row["selected_point_families"])
    lines += ["", "Selected point families across outer folds: " + ", ".join(f"{k}={v}" for k, v in families.items())]
    markdown = ROOT / args.markdown_out
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
