"""Validate answer-admissibility gates from credal evidence geometry.

This is an offline check for the revised paper idea:

    evidence experts -> credal set -> answer admissibility

It reuses logged OESC feature rows and gold states. No LLM calls are made.
The main comparison is risk/coverage for several scalar answer scores:
point posterior scores, entropy/variance baselines, and robust credal scores
based on lower/upper probabilities and diameter.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings(
    "ignore",
    message=r"(divide by zero|overflow|invalid value) encountered in matmul",
    category=RuntimeWarning,
    module=r"sklearn\..*",
)

from oesc_rag.controller.credal_controller import (  # noqa: E402
    bounded_contraction_ratio,
    credal_diagnostics,
    get_extreme_distributions,
)
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import STATE_LABELS, StateFeatures  # noqa: E402


ANSWER_STATE = "sufficient"
POINT_SCORE_NAMES = (
    "point_sufficient",
    "point_margin",
    "entropy_confidence",
)

CREDAL_SCORE_NAMES = (
    "ensemble_variance_penalty",
    "diameter_penalty",
    "lower_sufficient",
    "lower_diameter",
    "robust_margin",
    "credal_margin_diameter",
)

DYNAMIC_SCORE_NAMES = (
    "lower_dynamic",
    "lower_contraction",
    "diameter_contraction",
    "diameter_expansion",
    "credal_dynamics",
    "credal_dynamics_conservative",
)

TUNED_SCORE_NAMES = (
    "point_tuned",
    "credal_tuned",
    "credal_dynamics_tuned",
)

LEARNED_SCORE_NAMES = (
    "learned_signature",
    "learned_credal_signature",
    "learned_raw",
    "learned_point",
    "learned_credal",
    "learned_raw_credal",
    "learned_all",
)

SCORE_NAMES = POINT_SCORE_NAMES + CREDAL_SCORE_NAMES + DYNAMIC_SCORE_NAMES + TUNED_SCORE_NAMES + LEARNED_SCORE_NAMES

DATASETS = {
    "esc": {
        "benchmark": "data/benchmark/samples_full.json",
        "source_results": "data/results/oesc_full_rule_boundary.json",
    },
    "real": {
        "benchmark": "data/benchmark/oesc_real.json",
        "source_results": "data/results/real/oesc_full_rule_boundary.json",
    },
}


def _stratified_split(samples: dict[str, Any], frac_train: float, seed: int) -> tuple[set[str], set[str]]:
    rng = np.random.default_rng(seed)
    by_state: dict[str, list[str]] = defaultdict(list)
    for sid, sample in samples.items():
        by_state[sample.gold_state].append(sid)
    train: list[str] = []
    test: list[str] = []
    for _state, ids in sorted(by_state.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        k = int(round(len(ids) * frac_train))
        train.extend(ids[:k])
        test.extend(ids[k:])
    return set(train), set(test)


def _previous_features(row: dict) -> StateFeatures | None:
    rounds = row.get("rounds") or []
    for rr in reversed(rounds[:-1]):
        if rr.get("features"):
            return StateFeatures(**rr["features"])
    return None


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p / max(float(p.sum()), 1e-12)
    return float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(len(p)))


def _scores(row: dict, sample: Any, expert_mode: str) -> dict[str, float]:
    features = StateFeatures(**row["features"])
    previous = _previous_features(row)
    diag_obj = credal_diagnostics(
        features,
        previous_features=previous,
        time_sensitive=is_time_sensitive(sample.question),
        expert_mode=expert_mode,
    )
    dists = get_extreme_distributions(
        features,
        time_sensitive=is_time_sensitive(sample.question),
        expert_mode=expert_mode,
    )
    diag = {
        "diameter": diag_obj.diameter,
        "center": diag_obj.center,
        "lower": diag_obj.lower,
        "upper": diag_obj.upper,
    }

    suff_idx = list(STATE_LABELS).index(ANSWER_STATE)
    center = np.asarray([diag["center"][s] for s in STATE_LABELS], dtype=float)
    lower_suff = float(diag["lower"][ANSWER_STATE])
    upper_non = max(float(diag["upper"][s]) for s in STATE_LABELS if s != ANSWER_STATE)
    center_non = max(float(diag["center"][s]) for s in STATE_LABELS if s != ANSWER_STATE)
    ent = _entropy(center)
    top_is_sufficient = int(np.argmax(center)) == suff_idx
    entropy_confidence = (1.0 - ent) if top_is_sufficient else -ent
    suff_std = float(np.std(dists[:, suff_idx]))

    robust_margin = lower_suff - upper_non
    contraction_ratio = bounded_contraction_ratio(diag_obj.contraction_ratio)
    center_shift = diag_obj.center_shift if diag_obj.center_shift is not None else 0.0
    contraction = max(0.0, 1.0 - float(contraction_ratio))
    expansion = max(0.0, float(contraction_ratio) - 1.0)
    scores = {
        "point_sufficient": float(center[suff_idx]),
        "point_margin": float(center[suff_idx] - center_non),
        "entropy_confidence": float(entropy_confidence),
        "ensemble_variance_penalty": float(center[suff_idx] - suff_std),
        "diameter_penalty": float(center[suff_idx] - diag["diameter"]),
        "lower_sufficient": lower_suff,
        "lower_diameter": float(lower_suff - diag["diameter"]),
        "robust_margin": float(robust_margin),
        "credal_margin_diameter": float(robust_margin - diag["diameter"]),
        "lower_dynamic": float(lower_suff - diag["diameter"] - expansion),
        "lower_contraction": float(lower_suff - diag["diameter"] - expansion + contraction),
        "diameter_contraction": float(robust_margin - diag["diameter"] - expansion + contraction),
        "diameter_expansion": float(robust_margin - diag["diameter"] - 2.0 * expansion),
        "credal_dynamics": float(
            robust_margin - diag["diameter"] - expansion - 0.5 * center_shift + 0.5 * contraction
        ),
        "credal_dynamics_conservative": float(
            robust_margin - 1.5 * diag["diameter"] - 2.0 * expansion - center_shift + 0.25 * contraction
        ),
    }

    # Parametric but still symbolic credal gates.  These are selected on the
    # train split only and keep the final decision as thresholding one scalar.
    for lam in (0.25, 0.50, 0.75, 1.00, 1.50, 2.00):
        scores[f"credal_rm_d{lam:g}"] = float(robust_margin - lam * diag["diameter"])
        scores[f"credal_low_d{lam:g}"] = float(lower_suff - lam * diag["diameter"])
    for beta in (0.25, 0.50, 0.75):
        scores[f"credal_low_upper{beta:g}"] = float(lower_suff - beta * upper_non)
        scores[f"credal_mix{beta:g}"] = float((1.0 - beta) * lower_suff + beta * center[suff_idx] - upper_non)
    for lam in (0.25, 0.50, 1.00):
        scores[f"credal_var_d{lam:g}"] = float(lower_suff - upper_non - suff_std - lam * diag["diameter"])
    return scores


def _raw_feature_vector(row: dict, sample: Any) -> list[float]:
    features = StateFeatures(**row["features"])
    current = np.asarray(features.as_vector(), dtype=float)
    previous = _previous_features(row)
    if previous is None:
        prev_vec = np.zeros_like(current)
        delta = np.zeros_like(current)
        has_previous = 0.0
    else:
        prev_vec = np.asarray(previous.as_vector(), dtype=float)
        delta = current - prev_vec
        has_previous = 1.0
    return (
        current.tolist()
        + prev_vec.tolist()
        + delta.tolist()
        + [has_previous, float(is_time_sensitive(sample.question))]
    )


def _signature_feature_vector(row: dict, sample: Any) -> list[float]:
    features = StateFeatures(**row["features"])
    return features.as_vector() + [float(is_time_sensitive(sample.question))]


def _score_feature_names(scores_by_id: dict[str, dict[str, float]], family: str) -> list[str]:
    example = next(iter(scores_by_id.values()))
    names = sorted(example)
    if family == "point":
        return [name for name in POINT_SCORE_NAMES if name in example]
    if family == "credal":
        explicit = set(CREDAL_SCORE_NAMES + DYNAMIC_SCORE_NAMES)
        return [name for name in names if name in explicit]
    if family == "all_scores":
        return names
    raise ValueError(f"unknown score feature family: {family}")


def _learned_feature_matrix(
    rows_by_id: dict[str, dict],
    samples: dict[str, Any],
    scores_by_id: dict[str, dict[str, float]],
    ids: list[str],
    family: str,
) -> tuple[np.ndarray, list[str]]:
    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    if family in {"signature", "credal_signature"}:
        blocks.append(np.asarray([_signature_feature_vector(rows_by_id[sid], samples[sid]) for sid in ids], dtype=float))
        feature_names.extend([f"raw:{name}" for name in StateFeatures.feature_names()])
        feature_names.append("meta:time_sensitive")
    if family in {"raw", "raw_credal", "all"}:
        blocks.append(np.asarray([_raw_feature_vector(rows_by_id[sid], samples[sid]) for sid in ids], dtype=float))
        raw_names = StateFeatures.feature_names()
        feature_names.extend([f"raw:{name}" for name in raw_names])
        feature_names.extend([f"prev:{name}" for name in raw_names])
        feature_names.extend([f"delta:{name}" for name in raw_names])
        feature_names.extend(["meta:has_previous", "meta:time_sensitive"])
    if family in {"point", "all"}:
        names = _score_feature_names(scores_by_id, "point")
        blocks.append(np.asarray([[scores_by_id[sid][name] for name in names] for sid in ids], dtype=float))
        feature_names.extend([f"point:{name}" for name in names])
    if family in {"credal", "credal_signature", "raw_credal", "all"}:
        names = _score_feature_names(scores_by_id, "credal")
        blocks.append(np.asarray([[scores_by_id[sid][name] for name in names] for sid in ids], dtype=float))
        feature_names.extend([f"credal:{name}" for name in names])
    if not blocks:
        raise ValueError(f"unknown learned feature family: {family}")
    return np.concatenate(blocks, axis=1), feature_names


def _fit_learned_scores(
    train_x: np.ndarray,
    train_safe: np.ndarray,
    test_x: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    class_counts = np.bincount(train_safe.astype(int), minlength=2)
    min_class = int(np.min(class_counts))
    candidates: list[tuple[float, str | None]] = []
    for c in (0.03, 0.10, 0.30, 1.00, 3.00, 10.00):
        candidates.append((c, None))
        candidates.append((c, "balanced"))

    best: dict[str, Any] | None = None
    best_oof: np.ndarray | None = None
    if min_class >= 2:
        n_splits = min(5, min_class)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for c, class_weight in candidates:
            oof = np.zeros(len(train_safe), dtype=float)
            for train_idx, valid_idx in splitter.split(train_x, train_safe):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=c,
                        class_weight=class_weight,
                        max_iter=5000,
                        random_state=seed,
                    ),
                )
                model.fit(train_x[train_idx], train_safe[train_idx])
                oof[valid_idx] = model.predict_proba(train_x[valid_idx])[:, 1]
            auc = _auc_safe_unsafe(oof, train_safe)
            key = (auc, -abs(math.log10(c)), 1.0 if class_weight is None else 0.0)
            if best is None or key > best["key"]:
                best = {
                    "C": c,
                    "class_weight": class_weight,
                    "inner_auc": auc,
                    "key": key,
                }
                best_oof = oof
    else:
        best = {"C": 1.0, "class_weight": None, "inner_auc": 0.0, "key": (0.0, 0.0, 1.0)}

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(best["C"]),
            class_weight=best["class_weight"],
            max_iter=5000,
            random_state=seed,
        ),
    )
    model.fit(train_x, train_safe)
    train_scores = model.predict_proba(train_x)[:, 1]
    test_scores = model.predict_proba(test_x)[:, 1]
    calibration_scores = best_oof if best_oof is not None else train_scores
    return train_scores, calibration_scores, test_scores, {
        "model": "logistic_regression",
        "C": float(best["C"]),
        "class_weight": best["class_weight"] or "none",
        "inner_auc": float(best["inner_auc"]),
        "threshold_calibration": "cross_fitted_train_scores" if best_oof is not None else "in_sample_train_scores",
    }


def _learned_gate_block(
    rows_by_id: dict[str, dict],
    samples: dict[str, Any],
    scores_by_id: dict[str, dict[str, float]],
    train_ids: list[str],
    test_ids: list[str],
    train_safe: np.ndarray,
    test_safe: np.ndarray,
    family: str,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, Any]:
    train_x, feature_names = _learned_feature_matrix(rows_by_id, samples, scores_by_id, train_ids, family)
    test_x, _ = _learned_feature_matrix(rows_by_id, samples, scores_by_id, test_ids, family)
    train_scores, calibration_scores, test_scores, selected = _fit_learned_scores(train_x, train_safe, test_x, seed)
    calibrated = {}
    for alpha in args.alphas:
        threshold, train_metrics = _calibrate_threshold(calibration_scores, train_safe, alpha)
        calibrated[str(alpha)] = {
            "threshold": threshold,
            "train": train_metrics,
            "train_refit": _gate_metrics(train_scores, train_safe, threshold),
            "test": _gate_metrics(test_scores, test_safe, threshold),
        }
    return {
        "safe_unsafe_auc": _auc_safe_unsafe(test_scores, test_safe),
        "selected_model": selected,
        "n_features": len(feature_names),
        "curve": _coverage_curve(test_scores, test_safe, args.coverage_grid),
        "calibrated": calibrated,
    }


def _gate_metrics(scores: np.ndarray, safe: np.ndarray, threshold: float) -> dict[str, float]:
    answered = scores >= threshold
    n = len(scores)
    n_answered = int(np.sum(answered))
    safe_answered = answered & safe
    unsafe_answered = answered & ~safe
    safe_total = int(np.sum(safe))
    unsafe_total = int(np.sum(~safe))
    false_answers = int(np.sum(unsafe_answered))
    true_answers = int(np.sum(safe_answered))
    return {
        "threshold": float(threshold),
        "coverage": float(n_answered / n) if n else 0.0,
        "closure_recall": float(true_answers / safe_total) if safe_total else 0.0,
        "false_answer_rate": float(false_answers / unsafe_total) if unsafe_total else 0.0,
        "answer_error_rate": float(false_answers / n_answered) if n_answered else 0.0,
        "answer_precision": float(true_answers / n_answered) if n_answered else 0.0,
        "n_answered": n_answered,
        "false_answers": false_answers,
        "true_answers": true_answers,
    }


def _threshold_for_top_k(scores: np.ndarray, k: int) -> float:
    if k <= 0:
        return float("inf")
    if k >= len(scores):
        return float(np.min(scores) - 1e-12)
    return float(np.sort(scores)[::-1][k - 1])


def _coverage_curve(scores: np.ndarray, safe: np.ndarray, grid: list[float]) -> list[dict[str, float]]:
    out = []
    n = len(scores)
    for target in grid:
        k = max(1, min(n, int(round(target * n))))
        metrics = _gate_metrics(scores, safe, _threshold_for_top_k(scores, k))
        metrics["target_coverage"] = float(target)
        out.append(metrics)
    return out


def _calibrate_threshold(scores: np.ndarray, safe: np.ndarray, alpha: float) -> tuple[float, dict[str, float]]:
    order = np.argsort(scores)[::-1]
    best_threshold = float("inf")
    best_metrics = _gate_metrics(scores, safe, best_threshold)
    for k in range(1, len(scores) + 1):
        threshold = _threshold_for_top_k(scores, k)
        metrics = _gate_metrics(scores, safe, threshold)
        if metrics["false_answer_rate"] <= alpha and metrics["coverage"] >= best_metrics["coverage"]:
            best_threshold = threshold
            best_metrics = metrics
    # Touch order so linters do not complain if checks are added later.
    _ = order
    return best_threshold, best_metrics


def _calibrate_threshold_with_buffer(
    scores: np.ndarray,
    safe: np.ndarray,
    alpha: float,
    buffer: float,
) -> tuple[float, dict[str, float]]:
    return _calibrate_threshold(scores, safe, max(0.0, alpha * buffer))


def _candidate_names(scores_by_id: dict[str, dict[str, float]], family: str) -> list[str]:
    example = next(iter(scores_by_id.values()))
    names = sorted(example)
    if family == "point":
        return [name for name in names if name in POINT_SCORE_NAMES]
    if family == "credal_static":
        return [
            name
            for name in names
            if name in CREDAL_SCORE_NAMES
            or name.startswith("credal_rm_")
            or name.startswith("credal_low_")
            or name.startswith("credal_mix")
            or name.startswith("credal_var_")
        ]
    if family == "credal":
        return [name for name in names if name not in POINT_SCORE_NAMES]
    if family == "dynamic":
        return [
            name
            for name in names
            if name in DYNAMIC_SCORE_NAMES or name.startswith("dyn_")
        ]
    raise ValueError(f"unknown score family: {family}")


def _select_score_and_threshold(
    scores_by_id: dict[str, dict[str, float]],
    ids: list[str],
    safe: np.ndarray,
    alpha: float,
    family: str,
    buffers: tuple[float, ...] = (1.0,),
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for name in _candidate_names(scores_by_id, family):
        scores = np.asarray([scores_by_id[sid][name] for sid in ids], dtype=float)
        auc = _auc_safe_unsafe(scores, safe)
        for buffer in buffers:
            threshold, metrics = _calibrate_threshold_with_buffer(scores, safe, alpha, buffer)
            # Primary: train coverage under buffered risk budget. Tie-breaks
            # favour cleaner train FAR, then safe/unsafe ranking.
            key = (
                float(metrics["coverage"]),
                -float(metrics["false_answer_rate"]),
                auc,
            )
            if best is None or key > best["key"]:
                best = {
                    "name": name,
                    "buffer": float(buffer),
                    "threshold": threshold,
                    "train": metrics,
                    "key": key,
                }
    if best is None:
        raise RuntimeError(f"no candidates for family={family}")
    return best


def _auc_safe_unsafe(scores: np.ndarray, safe: np.ndarray) -> float:
    pos = scores[safe]
    neg = scores[~safe]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    wins = 0.0
    for x in pos:
        wins += float(np.sum(x > neg))
        wins += 0.5 * float(np.sum(x == neg))
    return float(wins / (len(pos) * len(neg)))


def _mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else 0.0


def _std(xs: list[float]) -> float:
    return float(statistics.stdev(xs)) if len(xs) > 1 else 0.0


def _run_seed(args: argparse.Namespace, dataset_name: str, seed: int) -> dict[str, Any]:
    spec = DATASETS[dataset_name]
    samples = {s.id: s for s in load_benchmark(str(ROOT / spec["benchmark"]))}
    with (ROOT / spec["source_results"]).open("r", encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "features" in r and r.get("sample_id") in samples]
    rows_by_id = {r["sample_id"]: r for r in rows}
    split_samples = {sid: sample for sid, sample in samples.items() if sid in rows_by_id}
    train_ids, test_ids = _stratified_split(split_samples, args.frac_train, seed)

    all_scores: dict[str, dict[str, float]] = {}
    safe_by_id: dict[str, bool] = {}
    for sid, sample in split_samples.items():
        all_scores[sid] = _scores(rows_by_id[sid], sample, args.expert_mode)
        safe_by_id[sid] = sample.gold_action == "answer" or sample.gold_state == ANSWER_STATE

    train_safe = np.asarray([safe_by_id[sid] for sid in sorted(train_ids)], dtype=bool)
    test_safe = np.asarray([safe_by_id[sid] for sid in sorted(test_ids)], dtype=bool)

    by_score = {}
    base_names = POINT_SCORE_NAMES + CREDAL_SCORE_NAMES + DYNAMIC_SCORE_NAMES
    for name in base_names:
        train_scores = np.asarray([all_scores[sid][name] for sid in sorted(train_ids)], dtype=float)
        test_scores = np.asarray([all_scores[sid][name] for sid in sorted(test_ids)], dtype=float)
        calibrated = {}
        for alpha in args.alphas:
            threshold, train_metrics = _calibrate_threshold(train_scores, train_safe, alpha)
            test_metrics = _gate_metrics(test_scores, test_safe, threshold)
            calibrated[str(alpha)] = {
                "threshold": threshold,
                "train": train_metrics,
                "test": test_metrics,
            }
        by_score[name] = {
            "safe_unsafe_auc": _auc_safe_unsafe(test_scores, test_safe),
            "curve": _coverage_curve(test_scores, test_safe, args.coverage_grid),
            "calibrated": calibrated,
        }

    train_id_list = sorted(train_ids)
    test_id_list = sorted(test_ids)
    for tuned_name, family in (
        ("point_tuned", "point"),
        ("credal_tuned", "credal_static"),
        ("credal_dynamics_tuned", "dynamic"),
    ):
        calibrated = {}
        for alpha in args.alphas:
            selected = _select_score_and_threshold(
                all_scores,
                train_id_list,
                train_safe,
                alpha,
                family,
                buffers=tuple(float(x) for x in args.risk_buffers),
            )
            selected_name = selected["name"]
            train_scores = np.asarray([all_scores[sid][selected_name] for sid in train_id_list], dtype=float)
            test_scores = np.asarray([all_scores[sid][selected_name] for sid in test_id_list], dtype=float)
            test_metrics = _gate_metrics(test_scores, test_safe, float(selected["threshold"]))
            calibrated[str(alpha)] = {
                "selected_score": selected_name,
                "selected_buffer": selected["buffer"],
                "threshold": float(selected["threshold"]),
                "train": selected["train"],
                "test": test_metrics,
            }
        # For fixed coverage, choose by train AUC and reuse the selected score.
        selected_auc = max(
            _candidate_names(all_scores, family),
            key=lambda name: _auc_safe_unsafe(
                np.asarray([all_scores[sid][name] for sid in train_id_list], dtype=float),
                train_safe,
            ),
        )
        test_scores = np.asarray([all_scores[sid][selected_auc] for sid in test_id_list], dtype=float)
        by_score[tuned_name] = {
            "safe_unsafe_auc": _auc_safe_unsafe(test_scores, test_safe),
            "selected_auc_score": selected_auc,
            "curve": _coverage_curve(test_scores, test_safe, args.coverage_grid),
            "calibrated": calibrated,
        }

    learned_families = {
        "learned_signature": "signature",
        "learned_credal_signature": "credal_signature",
        "learned_raw": "raw",
        "learned_point": "point",
        "learned_credal": "credal",
        "learned_raw_credal": "raw_credal",
        "learned_all": "all",
    }
    if not args.skip_learned:
        for score_name, family in learned_families.items():
            by_score[score_name] = _learned_gate_block(
                rows_by_id,
                split_samples,
                all_scores,
                train_id_list,
                test_id_list,
                train_safe,
                test_safe,
                family,
                args,
                seed,
            )

    return {
        "dataset": dataset_name,
        "expert_mode": args.expert_mode,
        "seed": seed,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "train_safe_rate": float(np.mean(train_safe)) if len(train_safe) else 0.0,
        "test_safe_rate": float(np.mean(test_safe)) if len(test_safe) else 0.0,
        "scores": by_score,
    }


def _summarize(per_seed: list[dict[str, Any]], alphas: list[float], coverage_grid: list[float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dataset in sorted({r["dataset"] for r in per_seed}):
        rows = [r for r in per_seed if r["dataset"] == dataset]
        out[dataset] = {}
        score_names = [name for name in SCORE_NAMES if name in rows[0]["scores"]]
        for score_name in score_names:
            aucs = [float(r["scores"][score_name]["safe_unsafe_auc"]) for r in rows]
            score_summary: dict[str, Any] = {
                "safe_unsafe_auc": {"mean": _mean(aucs), "std": _std(aucs)},
                "coverage_curve": {},
                "calibrated": {},
            }
            if score_name in TUNED_SCORE_NAMES:
                selected = [r["scores"][score_name].get("selected_auc_score", "") for r in rows]
                score_summary["selected_auc_score_counts"] = {
                    name: selected.count(name) for name in sorted(set(selected))
                }
            for target in coverage_grid:
                target_key = str(target)
                vals: dict[str, list[float]] = defaultdict(list)
                for r in rows:
                    points = r["scores"][score_name]["curve"]
                    point = min(points, key=lambda p: abs(float(p["target_coverage"]) - target))
                    for metric in ("coverage", "false_answer_rate", "answer_error_rate", "closure_recall", "answer_precision"):
                        vals[metric].append(float(point[metric]))
                score_summary["coverage_curve"][target_key] = {
                    metric: {"mean": _mean(xs), "std": _std(xs)}
                    for metric, xs in vals.items()
                }
            for alpha in alphas:
                vals = defaultdict(list)
                selected = []
                buffers = []
                for r in rows:
                    block = r["scores"][score_name]["calibrated"][str(alpha)]
                    selected.append(block.get("selected_score", score_name))
                    if "selected_buffer" in block:
                        buffers.append(float(block["selected_buffer"]))
                    test = block["test"]
                    for metric in ("coverage", "false_answer_rate", "answer_error_rate", "closure_recall", "answer_precision"):
                        vals[metric].append(float(test[metric]))
                score_summary["calibrated"][str(alpha)] = {
                    metric: {"mean": _mean(xs), "std": _std(xs)}
                    for metric, xs in vals.items()
                }
                if score_name in TUNED_SCORE_NAMES:
                    score_summary["calibrated"][str(alpha)]["selected_score_counts"] = {
                        name: selected.count(name) for name in sorted(set(selected))
                    }
                    score_summary["calibrated"][str(alpha)]["selected_buffer"] = {
                        "mean": _mean(buffers),
                        "std": _std(buffers),
                    }
            out[dataset][score_name] = score_summary
    return out


def _fmt_stat(x: dict[str, float]) -> str:
    return f"{x['mean']:.3f}+/-{x['std']:.3f}"


def _write_markdown(summary: dict[str, Any], args: argparse.Namespace, path: Path) -> None:
    lines = [
        "# Credal answer-gate validation",
        "",
        "Offline validation of answer admissibility scores. FAR is measured as "
        "P(system answers | gold is not answerable). AER is measured as "
        "P(gold is not answerable | system answers).",
        "",
        "## Safe/unsafe ranking",
        "",
        "| Dataset | Score | AUC |",
        "|---|---|---:|",
    ]
    for dataset, by_score in summary.items():
        ordered = sorted(
            by_score.items(),
            key=lambda kv: kv[1]["safe_unsafe_auc"]["mean"],
            reverse=True,
        )
        for score_name, block in ordered:
            lines.append(f"| {dataset} | {score_name} | {_fmt_stat(block['safe_unsafe_auc'])} |")

    for target in args.coverage_grid:
        lines.extend(
            [
                "",
                f"## Risk at target coverage {target:.2f}",
                "",
                "| Dataset | Score | Coverage | FAR | AER | Closure | Precision |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for dataset, by_score in summary.items():
            ordered = sorted(
                by_score.items(),
                key=lambda kv: kv[1]["coverage_curve"][str(target)]["false_answer_rate"]["mean"],
            )
            for score_name, block in ordered:
                m = block["coverage_curve"][str(target)]
                lines.append(
                    f"| {dataset} | {score_name} | {_fmt_stat(m['coverage'])} | "
                    f"{_fmt_stat(m['false_answer_rate'])} | {_fmt_stat(m['answer_error_rate'])} | "
                    f"{_fmt_stat(m['closure_recall'])} | {_fmt_stat(m['answer_precision'])} |"
                )

    for alpha in args.alphas:
        lines.extend(
            [
                "",
                f"## Train-calibrated FAR <= {alpha:.2f}",
                "",
                "| Dataset | Score | Coverage | Test FAR | Test AER | Closure | Precision |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for dataset, by_score in summary.items():
            ordered = sorted(
                by_score.items(),
                key=lambda kv: (
                    kv[1]["calibrated"][str(alpha)]["false_answer_rate"]["mean"],
                    -kv[1]["calibrated"][str(alpha)]["coverage"]["mean"],
                ),
            )
            for score_name, block in ordered:
                m = block["calibrated"][str(alpha)]
                lines.append(
                    f"| {dataset} | {score_name} | {_fmt_stat(m['coverage'])} | "
                    f"{_fmt_stat(m['false_answer_rate'])} | {_fmt_stat(m['answer_error_rate'])} | "
                    f"{_fmt_stat(m['closure_recall'])} | {_fmt_stat(m['answer_precision'])} |"
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["esc", "real"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 42])
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--risk-buffers", nargs="+", type=float, default=[1.0])
    ap.add_argument("--coverage-grid", nargs="+", type=float, default=[0.10, 0.20, 0.30, 0.40, 0.50])
    ap.add_argument("--out", default="data/results/credal_answer_gate_validation.json")
    ap.add_argument("--markdown-out", default="data/results/credal_answer_gate_validation.md")
    ap.add_argument("--expert-mode", choices=["controller", "separated"], default="controller")
    ap.add_argument("--skip-learned", action="store_true")
    args = ap.parse_args()

    per_seed = []
    for dataset in args.datasets:
        for seed in args.seeds:
            print(f"[run] dataset={dataset} seed={seed}")
            per_seed.append(_run_seed(args, dataset, seed))

    summary = _summarize(per_seed, args.alphas, args.coverage_grid)
    out = {
        "strict_no_leakage": True,
        "note": "Offline answer-gate validation from logged OESC features; no LLM calls.",
        "score_names": list(SCORE_NAMES),
        "datasets": args.datasets,
        "seeds": args.seeds,
        "frac_train": args.frac_train,
        "expert_mode": args.expert_mode,
        "skip_learned": args.skip_learned,
        "alphas": args.alphas,
        "coverage_grid": args.coverage_grid,
        "summary": summary,
        "per_seed": per_seed,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_markdown(summary, args, md_path)
    print(md_path.read_text(encoding="utf-8"))
    print(f"JSON -> {out_path}")
    print(f"Markdown -> {md_path}")


if __name__ == "__main__":
    main()
