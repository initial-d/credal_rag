"""Ablate credal evidence-state geometry under strict train/test splits.

This script is intentionally offline: it reuses logged OESC feature rows and
trains only lightweight calibrators.  The goal is to isolate whether the gain
comes from the raw evidence signature alone or from the set-valued credal
geometry built on top of it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
    extreme_distributions,
)
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402
from oesc_rag.pipeline.freshness_scorer import is_time_sensitive  # noqa: E402
from oesc_rag.types import (  # noqa: E402
    CandidateAnswer,
    Claim,
    ClaimVerification,
    InformationNeed,
    PipelineResult,
    RetrievalRound,
    STATE_LABELS,
    STATE_TO_ACTION,
    StateFeatures,
)


ANSWER_IDX = list(STATE_LABELS).index("sufficient")
ABSTAIN_IDX = list(STATE_LABELS).index("unanswerable")
UNDER_IDX = list(STATE_LABELS).index("underspecified")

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

FEATURE_SETS = (
    "raw_signature",
    "point_center",
    "raw_plus_point",
    "raw_plus_bounds",
    "raw_plus_diameter",
    "raw_plus_dynamics",
    "full_credal",
)

METRICS = (
    "action_accuracy",
    "state_accuracy",
    "false_answer_rate",
    "over_abstention_rate",
    "closure_recall",
    "unnecessary_nonanswer_rate",
    "clarification_trigger_accuracy",
    "freshness_detection_accuracy",
    "cost_adjusted_utility",
)


def _stratified_split(samples: dict, frac_train: float, seed: int) -> tuple[set[str], set[str]]:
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


def _round_idx(row: dict) -> int:
    rounds = row.get("rounds") or []
    return int(rounds[-1].get("round_idx", 0)) if rounds else 0


def _result(row: dict) -> PipelineResult:
    feats = StateFeatures(**row["features"])
    cands = [
        CandidateAnswer(
            answer_text=a.get("answer_text", ""),
            claims=[Claim(**c) for c in a.get("claims", [])],
            confidence=a.get("confidence", 0.0),
            evidence_view_idx=a.get("evidence_view_idx", 0),
            missing_info=a.get("missing_info"),
        )
        for a in row.get("candidate_answers", [])
    ]
    rounds = [
        RetrievalRound(
            round_idx=rd.get("round_idx", 0),
            queries=rd.get("queries", []),
            new_doc_ids=rd.get("new_doc_ids", []),
            state=rd.get("state", ""),
            action=rd.get("action", ""),
            features=StateFeatures(**rd["features"]) if rd.get("features") else feats,
            llm_calls=rd.get("llm_calls", 0),
        )
        for rd in (row.get("rounds") or [])
    ]
    return PipelineResult(
        sample_id=row["sample_id"],
        predicted_state=row["predicted_state"],
        predicted_action=row["predicted_action"],
        features=feats,
        candidate_answers=cands,
        verifications=[ClaimVerification(**v) for v in row.get("verifications", [])],
        information_needs=[InformationNeed(**n) for n in row.get("information_needs", [])],
        final_answer=row.get("final_answer"),
        rounds=rounds,
        cost=row.get("cost") or {},
        method=row.get("method", "oesc-rag"),
        metadata=row.get("metadata", {}),
    )


def _selection_score(y_true: np.ndarray, y_pred: np.ndarray, objective: str) -> float:
    acc = float(np.mean(y_pred == y_true)) if len(y_true) else 0.0
    recalls = []
    for cls in sorted(set(y_true.tolist())):
        mask = y_true == cls
        if np.any(mask):
            recalls.append(float(np.mean(y_pred[mask] == cls)))
    balanced = float(np.mean(recalls)) if recalls else 0.0
    non_answer = y_true != ANSWER_IDX
    far = float(np.mean(y_pred[non_answer] == ANSWER_IDX)) if np.any(non_answer) else 0.0
    answer = y_true == ANSWER_IDX
    unr = float(np.mean(y_pred[answer] != ANSWER_IDX)) if np.any(answer) else 0.0
    oar = float(np.mean(y_pred[answer] == ABSTAIN_IDX)) if np.any(answer) else 0.0
    under = y_true == UNDER_IDX
    under_recall = float(np.mean(y_pred[under] == UNDER_IDX)) if np.any(under) else 0.0
    suff_recall = float(np.mean(y_pred[answer] == ANSWER_IDX)) if np.any(answer) else 0.0
    scores = {
        "accuracy": acc,
        "balanced": balanced,
        "safety": acc - 0.5 * far - 0.2 * unr,
        "closure": acc - 0.5 * far - 0.2 * oar,
        "boundary": balanced + 0.30 * under_recall + 0.20 * suff_recall - 0.5 * far - 0.10 * unr,
    }
    return scores.get(objective, acc)


def _make_estimator(family: str, c: float | None = None, gamma: str | float | None = None, seed: int = 0):
    if family == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if family == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, C=c or 1.0, class_weight="balanced", random_state=seed),
        )
    if family == "kernel":
        return make_pipeline(
            StandardScaler(),
            SVC(C=c or 1.0, gamma=gamma or "scale", kernel="rbf", class_weight="balanced", random_state=seed),
        )
    raise ValueError(f"unknown family: {family}")


def _fit_train_cv(X: np.ndarray, y: np.ndarray, seed: int, objective: str, tune_c: list[float], tune_gamma: list[str | float]):
    specs: list[tuple[str, float | None, str | float | None]] = [("lda", None, None)]
    for c in tune_c:
        specs.append(("logistic", c, None))
        for gamma in tune_gamma:
            specs.append(("kernel", c, gamma))

    min_class = min(int(np.sum(y == cls)) for cls in sorted(set(y.tolist())))
    n_splits = max(2, min(5, min_class))
    best = {"score": -1e9, "family": None, "C": None, "gamma": None}
    cv_scores: dict[str, float] = {}
    for family, c, gamma in specs:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        preds = np.zeros_like(y)
        for tr_idx, val_idx in skf.split(X, y):
            clf = _make_estimator(family, c, gamma, seed)
            clf.fit(X[tr_idx], y[tr_idx])
            preds[val_idx] = clf.predict(X[val_idx])
        score = _selection_score(y, preds, objective)
        key = family
        if c is not None:
            key += f":C={c}"
        if gamma is not None:
            key += f",gamma={gamma}"
        cv_scores[key] = float(score)
        if score > best["score"]:
            best = {"score": float(score), "family": family, "C": c, "gamma": gamma}

    clf = _make_estimator(str(best["family"]), best["C"], best["gamma"], seed)
    clf.fit(X, y)
    return clf, best, cv_scores


def _feature_vector(row: dict, sample, feature_set: str) -> list[float]:
    features = StateFeatures(**row["features"])
    previous = _previous_features(row)
    time_sensitive = is_time_sensitive(sample.question)
    diag = credal_diagnostics(features, previous_features=previous, time_sensitive=time_sensitive)
    raw = features.as_vector()
    center = [diag.center[s] for s in STATE_LABELS]
    lower = [diag.lower[s] for s in STATE_LABELS]
    upper = [diag.upper[s] for s in STATE_LABELS]
    diameter = [diag.diameter]
    dynamics = [
        diag.diameter,
        bounded_contraction_ratio(diag.contraction_ratio),
        diag.center_shift if diag.center_shift is not None else 0.0,
        1.0 if diag.triggered_shift else 0.0,
    ]
    if feature_set == "raw_signature":
        return raw
    if feature_set == "point_center":
        return center
    if feature_set == "raw_plus_point":
        return raw + center
    if feature_set == "raw_plus_bounds":
        return raw + center + lower + upper
    if feature_set == "raw_plus_diameter":
        return raw + center + lower + upper + diameter
    if feature_set == "raw_plus_dynamics":
        return raw + center + lower + upper + dynamics
    if feature_set == "full_credal":
        extremes = extreme_distributions(features, time_sensitive=time_sensitive).reshape(-1).tolist()
        return raw + center + lower + upper + dynamics + extremes
    raise ValueError(f"unknown feature set: {feature_set}")


def _run_one(args: argparse.Namespace, dataset_name: str, feature_set: str, seed: int) -> dict:
    spec = DATASETS[dataset_name]
    samples = {s.id: s for s in load_benchmark(str(ROOT / spec["benchmark"]))}
    with (ROOT / spec["source_results"]).open("r", encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "features" in r and r.get("sample_id") in samples]
    rows_by_id = {r["sample_id"]: r for r in rows}
    split_samples = {sid: s for sid, s in samples.items() if sid in rows_by_id}
    train_ids, test_ids = _stratified_split(split_samples, args.frac_train, seed)
    label_names = list(STATE_LABELS)
    label_to_idx = {s: i for i, s in enumerate(label_names)}

    X_train = np.asarray(
        [_feature_vector(rows_by_id[sid], split_samples[sid], feature_set) for sid in sorted(train_ids)],
        dtype=float,
    )
    y_train = np.asarray([label_to_idx[split_samples[sid].gold_state] for sid in sorted(train_ids)], dtype=int)
    clf, best, cv_scores = _fit_train_cv(
        X_train,
        y_train,
        seed=seed,
        objective=args.selection_objective,
        tune_c=[float(x) for x in args.tune_c.split(",") if x.strip()],
        tune_gamma=[x if x == "scale" else float(x) for x in args.tune_gamma.split(",") if x.strip()],
    )

    out_rows = []
    for sid in sorted(test_ids):
        row = copy.deepcopy(rows_by_id[sid])
        vec = np.asarray(_feature_vector(row, split_samples[sid], feature_set), dtype=float).reshape(1, -1)
        state = label_names[int(clf.predict(vec)[0])]
        row["predicted_state"] = state
        row["predicted_action"] = STATE_TO_ACTION.get(state, "abstain")
        row.setdefault("metadata", {})["feature_set"] = feature_set
        row["metadata"]["strict_no_leakage"] = True
        out_rows.append(row)

    results = [_result(r) for r in out_rows]
    summary = summarize(results, {sid: split_samples[sid] for sid in test_ids})
    row = {
        "dataset": dataset_name,
        "feature_set": feature_set,
        "seed": seed,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "selected_family": best["family"],
        "selected_C": best["C"],
        "selected_gamma": best["gamma"],
        "train_cv_score": best["score"],
        "cv_scores": cv_scores,
    }
    for metric in METRICS:
        row[metric] = float(summary.get(metric, 0.0))
    row["per_class_state"] = summary["per_class_state"]
    return row


def _stat(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = statistics.mean(values) if values else 0.0
    std = statistics.stdev(values) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95_low": mean - 1.96 * sem, "ci95_high": mean + 1.96 * sem}


def _summarize(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        out[dataset] = {}
        for feature_set in FEATURE_SETS:
            subset = [r for r in rows if r["dataset"] == dataset and r["feature_set"] == feature_set]
            if not subset:
                continue
            out[dataset][feature_set] = {
                "n_seeds": len(subset),
                "selected_family_counts": dict(Counter(r["selected_family"] for r in subset)),
                "metrics": {m: _stat([float(r[m]) for r in subset]) for m in METRICS},
                "train_cv_score": _stat([float(r["train_cv_score"]) for r in subset]),
                "per_seed": subset,
            }
    return out


def _fmt(x: dict[str, float]) -> str:
    return f"{x['mean']:.3f}+/-{x['std']:.3f}"


def _write_md(summary: dict, path: Path) -> None:
    lines = [
        "# Credal geometry ablation",
        "",
        "All rows are held-out test results.  Each seed uses a fresh stratified split; "
        "model family and hyperparameters are selected by train-fold CV only.",
        "",
        "| Dataset | Feature set | Seeds | Family counts | ActionAcc | FAR | OAR | Closure | Clarify | Fresh | Utility | Train-CV |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, by_feature in summary.items():
        for feature_set in FEATURE_SETS:
            if feature_set not in by_feature:
                continue
            block = by_feature[feature_set]
            m = block["metrics"]
            fams = ", ".join(f"{k}:{v}" for k, v in sorted(block["selected_family_counts"].items()))
            lines.append(
                f"| {dataset} | {feature_set} | {block['n_seeds']} | {fams} | "
                f"{_fmt(m['action_accuracy'])} | {_fmt(m['false_answer_rate'])} | "
                f"{_fmt(m['over_abstention_rate'])} | {_fmt(m['closure_recall'])} | "
                f"{_fmt(m['clarification_trigger_accuracy'])} | {_fmt(m['freshness_detection_accuracy'])} | "
                f"{_fmt(m['cost_adjusted_utility'])} | {_fmt(block['train_cv_score'])} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["esc", "real"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 42])
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--selection-objective", choices=["accuracy", "balanced", "safety", "closure", "boundary"], default="boundary")
    ap.add_argument("--tune-c", default="0.1,0.3,1,3,10")
    ap.add_argument("--tune-gamma", default="scale,0.01,0.03")
    ap.add_argument("--out", default="data/results/credal_geometry_ablation_report.json")
    ap.add_argument("--markdown-out", default="data/results/credal_geometry_ablation_report.md")
    ap.add_argument("--model-dir", default="data/models/geometry_ablation")
    args = ap.parse_args()

    rows: list[dict] = []
    model_dir = ROOT / args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        for feature_set in FEATURE_SETS:
            for seed in args.seeds:
                print(f"[run] dataset={dataset} feature={feature_set} seed={seed}")
                row = _run_one(args, dataset, feature_set, seed)
                rows.append(row)

    summary = {
        "strict_no_leakage": True,
        "frac_train": args.frac_train,
        "selection_objective": args.selection_objective,
        "feature_sets": list(FEATURE_SETS),
        "seeds": args.seeds,
        "datasets": _summarize(rows),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_md(summary["datasets"], md_path)

    print(md_path.read_text(encoding="utf-8"))
    print(f"JSON -> {out_path}")
    print(f"Markdown -> {md_path}")


if __name__ == "__main__":
    main()
