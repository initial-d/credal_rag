"""Component and source-correlation stress tests for OESC-RAG.

The script runs offline stress tests from cached OESC feature logs.  It targets
three validation concerns:

1. compare a SURE-RAG-style component baseline against OESC features;
2. isolate source confounding with a Hotpot-only OESC-Real subset;
3. collate same-split point/credal answer-gate evidence.

No LLM calls are made.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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
    "sure_style",
    "oesc_signature",
    "oesc_signature_credal",
    "oesc_full_extreme",
)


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


def _source_group(sample: Any) -> str:
    sources = sorted({d.source for d in (sample.initial_evidence + sample.evidence_pool)})
    return "+".join(sources) or "unknown"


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


def _fit_train_cv(X: np.ndarray, y: np.ndarray, seed: int, objective: str):
    specs: list[tuple[str, float | None, str | float | None]] = [("lda", None, None)]
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        specs.append(("logistic", c, None))
        for gamma in ("scale", 0.01, 0.03):
            specs.append(("kernel", c, gamma))

    min_class = min(int(np.sum(y == cls)) for cls in sorted(set(y.tolist())))
    n_splits = max(2, min(5, min_class))
    best = {"score": -1e9, "family": None, "C": None, "gamma": None}
    for family, c, gamma in specs:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        preds = np.zeros_like(y)
        for tr_idx, val_idx in skf.split(X, y):
            clf = _make_estimator(family, c, gamma, seed)
            clf.fit(X[tr_idx], y[tr_idx])
            preds[val_idx] = clf.predict(X[val_idx])
        score = _selection_score(y, preds, objective)
        if score > best["score"]:
            best = {"score": float(score), "family": family, "C": c, "gamma": gamma}

    clf = _make_estimator(str(best["family"]), best["C"], best["gamma"], seed)
    clf.fit(X, y)
    return clf, best


def _feature_vector(row: dict, sample: Any, feature_set: str) -> list[float]:
    features = StateFeatures(**row["features"])
    previous = _previous_features(row)
    time_sensitive = is_time_sensitive(sample.question)
    diag = credal_diagnostics(features, previous_features=previous, time_sensitive=time_sensitive)
    raw = features.as_vector()
    sure_style = [
        features.need_coverage,
        features.answer_support,
        features.source_conflict,
        features.answer_disagreement,
        features.claim_disagreement,
        features.retrieval_novelty,
        features.freshness,
        float(time_sensitive),
    ]
    center = [diag.center[s] for s in STATE_LABELS]
    lower = [diag.lower[s] for s in STATE_LABELS]
    upper = [diag.upper[s] for s in STATE_LABELS]
    dynamics = [
        diag.diameter,
        bounded_contraction_ratio(diag.contraction_ratio),
        diag.center_shift if diag.center_shift is not None else 0.0,
        1.0 if diag.triggered_shift else 0.0,
    ]
    if feature_set == "sure_style":
        return sure_style
    if feature_set == "oesc_signature":
        return raw
    if feature_set == "oesc_signature_credal":
        return raw + center + lower + upper + dynamics
    if feature_set == "oesc_full_extreme":
        extremes = extreme_distributions(features, time_sensitive=time_sensitive).reshape(-1).tolist()
        return raw + center + lower + upper + dynamics + extremes
    raise ValueError(f"unknown feature set: {feature_set}")


def _run_action_block(
    dataset_name: str,
    feature_set: str,
    seed: int,
    frac_train: float,
    objective: str,
    subset: str,
) -> dict[str, Any]:
    spec = DATASETS[dataset_name]
    samples = {s.id: s for s in load_benchmark(str(ROOT / spec["benchmark"]))}
    with (ROOT / spec["source_results"]).open("r", encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "features" in r and r.get("sample_id") in samples]
    rows_by_id = {r["sample_id"]: r for r in rows}
    split_samples = {sid: sample for sid, sample in samples.items() if sid in rows_by_id}

    if subset == "hotpot_3state":
        keep_states = {"sufficient", "missing", "unanswerable"}
        split_samples = {
            sid: sample
            for sid, sample in split_samples.items()
            if _source_group(sample) == "hotpotqa" and sample.gold_state in keep_states
        }
    elif subset != "all":
        raise ValueError(f"unknown subset: {subset}")

    train_ids, test_ids = _stratified_split(split_samples, frac_train, seed)
    label_names = list(STATE_LABELS)
    label_to_idx = {s: i for i, s in enumerate(label_names)}
    X_train = np.asarray(
        [_feature_vector(rows_by_id[sid], split_samples[sid], feature_set) for sid in sorted(train_ids)],
        dtype=float,
    )
    y_train = np.asarray([label_to_idx[split_samples[sid].gold_state] for sid in sorted(train_ids)], dtype=int)
    clf, best = _fit_train_cv(X_train, y_train, seed=seed, objective=objective)

    out_rows = []
    for sid in sorted(test_ids):
        row = copy.deepcopy(rows_by_id[sid])
        vec = np.asarray(_feature_vector(row, split_samples[sid], feature_set), dtype=float).reshape(1, -1)
        state = label_names[int(clf.predict(vec)[0])]
        row["predicted_state"] = state
        row["predicted_action"] = STATE_TO_ACTION.get(state, "abstain")
        row.setdefault("metadata", {})["stress_feature_set"] = feature_set
        row["metadata"]["stress_subset"] = subset
        out_rows.append(row)

    results = [_result(r) for r in out_rows]
    summary = summarize(results, {sid: split_samples[sid] for sid in test_ids})
    return {
        "dataset": dataset_name,
        "subset": subset,
        "feature_set": feature_set,
        "seed": seed,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "source_group_counts": dict(Counter(_source_group(s) for s in split_samples.values())),
        "state_counts": dict(Counter(s.gold_state for s in split_samples.values())),
        "selected_family": best["family"],
        "train_cv_score": best["score"],
        "action_accuracy": float(summary["action_accuracy"]),
        "state_accuracy": float(summary["state_accuracy"]),
        "false_answer_rate": float(summary["false_answer_rate"]),
        "closure_recall": float(summary["closure_recall"]),
        "over_abstention_rate": float(summary["over_abstention_rate"]),
        "cost_adjusted_utility": float(summary["cost_adjusted_utility"]),
        "per_class_state": summary["per_class_state"],
    }


def _stat(xs: list[float]) -> dict[str, float]:
    n = len(xs)
    mean = statistics.mean(xs) if xs else 0.0
    std = statistics.stdev(xs) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - 1.96 * sem,
        "ci95_high": mean + 1.96 * sem,
    }


def _summarize_action(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = sorted({(r["dataset"], r["subset"], r["feature_set"]) for r in rows})
    for dataset, subset, feature_set in keys:
        group = [r for r in rows if (r["dataset"], r["subset"], r["feature_set"]) == (dataset, subset, feature_set)]
        out[f"{dataset}:{subset}:{feature_set}"] = {
            "dataset": dataset,
            "subset": subset,
            "feature_set": feature_set,
            "n_seeds": len(group),
            "n_train": int(round(statistics.mean(r["n_train"] for r in group))),
            "n_test": int(round(statistics.mean(r["n_test"] for r in group))),
            "source_group_counts": group[0]["source_group_counts"],
            "state_counts": group[0]["state_counts"],
            "selected_family_counts": dict(Counter(r["selected_family"] for r in group)),
            "metrics": {
                name: _stat([float(r[name]) for r in group])
                for name in (
                    "action_accuracy",
                    "false_answer_rate",
                    "closure_recall",
                    "over_abstention_rate",
                    "cost_adjusted_utility",
                    "train_cv_score",
                )
            },
        }
    return out


def _load_gate_digest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    digest: dict[str, Any] = {}
    wanted = (
        "learned_signature",
        "learned_point",
        "learned_credal",
        "learned_raw",
        "learned_raw_credal",
    )
    for dataset, by_score in summary.items():
        digest[dataset] = {}
        for score in wanted:
            if score not in by_score:
                continue
            block = by_score[score]
            digest[dataset][score] = {
                "auc": block["safe_unsafe_auc"],
                "cov10": block["coverage_curve"]["0.1"],
                "far005": block["calibrated"]["0.05"],
            }
    return digest


def _fmt_stat(x: dict[str, float]) -> str:
    return f"{x['mean']:.3f}+/-{x['std']:.3f}"


def _fmt_tex(x: dict[str, float]) -> str:
    return f"${x['mean']:.3f}{{\\pm}}{x['std']:.3f}$"


def _write_markdown(action_summary: dict[str, Any], gate_digest: dict[str, Any], path: Path) -> None:
    labels = {
        "sure_style": "SURE-style verifier features",
        "oesc_signature": "OESC diagnostic signature",
        "oesc_signature_credal": "OESC signature + credal coordinates",
        "oesc_full_extreme": "OESC full extreme set",
    }
    lines = [
        "# Reviewer-response stress tests",
        "",
        "Offline stress tests from logged OESC feature rows; no LLM calls.",
        "",
        "## Action-control component comparison",
        "",
        "| Dataset | Subset | Feature set | N train/test | ActionAcc | FAR | Closure | Utility |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, block in sorted(action_summary.items()):
        m = block["metrics"]
        lines.append(
            f"| {block['dataset']} | {block['subset']} | {labels.get(block['feature_set'], block['feature_set'])} | "
            f"{block['n_train']}/{block['n_test']} | {_fmt_stat(m['action_accuracy'])} | "
            f"{_fmt_stat(m['false_answer_rate'])} | {_fmt_stat(m['closure_recall'])} | "
            f"{_fmt_stat(m['cost_adjusted_utility'])} |"
        )
    if gate_digest:
        lines.extend(
            [
                "",
                "## Same-split answer-gate digest",
                "",
                "| Dataset | Gate | AUC | FAR@10% cov. | Precision@10% cov. | Coverage at train FAR<=0.05 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for dataset, by_score in gate_digest.items():
            for score, block in by_score.items():
                lines.append(
                    f"| {dataset} | {score} | {_fmt_stat(block['auc'])} | "
                    f"{_fmt_stat(block['cov10']['false_answer_rate'])} | "
                    f"{_fmt_stat(block['cov10']['answer_precision'])} | "
                    f"{_fmt_stat(block['far005']['coverage'])} |"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex(action_summary: dict[str, Any], path: Path) -> None:
    labels = {
        "sure_style": "SURE-style verifier",
        "oesc_signature": "OESC signature",
        "oesc_signature_credal": "OESC + credal coords",
        "oesc_full_extreme": "OESC full extreme set",
    }
    row_order = [
        ("esc", "all", "sure_style"),
        ("esc", "all", "oesc_signature"),
        ("esc", "all", "oesc_signature_credal"),
        ("real", "all", "sure_style"),
        ("real", "all", "oesc_signature"),
        ("real", "all", "oesc_signature_credal"),
        ("real", "hotpot_3state", "sure_style"),
        ("real", "hotpot_3state", "oesc_signature"),
        ("real", "hotpot_3state", "oesc_signature_credal"),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\linewidth,center}",
        r"\begin{tabular}{@{}lllcccc@{}}",
        r"\toprule",
        r"\textbf{Data} & \textbf{Subset} & \textbf{Representation} & \textbf{ActionAcc} & \textbf{FAR} & \textbf{Closure} & \textbf{Utility} \\",
        r"\midrule",
    ]
    previous_group = None
    for dataset, subset, feature_set in row_order:
        key = f"{dataset}:{subset}:{feature_set}"
        if key not in action_summary:
            continue
        group = (dataset, subset)
        if previous_group is not None and previous_group != group:
            lines.append(r"\midrule")
        previous_group = group
        block = action_summary[key]
        m = block["metrics"]
        data_label = r"\bench{}" if dataset == "esc" else "OESC-Real"
        subset_label = "all" if subset == "all" else "Hotpot-only 3-state"
        lines.append(
            f"{data_label} & {subset_label} & {labels[feature_set]} & "
            f"{_fmt_tex(m['action_accuracy'])} & {_fmt_tex(m['false_answer_rate'])} & "
            f"{_fmt_tex(m['closure_recall'])} & {_fmt_tex(m['cost_adjusted_utility'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\caption{\textbf{Controlled component and source-correlation stress tests.}",
            r"The SURE-style row uses only sufficiency, conflict/disagreement, retrieval-uncertainty,",
            r"and freshness verifier features, without credal coordinates or OESC-specific",
            r"criterion auditors.  OESC rows use the same strict six-seed train/test protocol.",
            r"The Hotpot-only subset controls source identity for the sufficient/missing/",
            r"unanswerable axis in OESC-Real; it does not test conflicting, underspecified,",
            r"or outdated states.}",
            r"\label{tab:component-source-stress}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 42])
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--selection-objective", default="boundary")
    ap.add_argument("--out", default="data/results/reviewer_response_experiments.json")
    ap.add_argument("--markdown-out", default="data/results/reviewer_response_experiments.md")
    ap.add_argument("--latex-out", default="paper/sections/tables/component_source_stress.tex")
    ap.add_argument(
        "--gate-report",
        default="data/results/credal_answer_gate_validation_learned_xfit.json",
    )
    args = ap.parse_args()

    action_rows: list[dict[str, Any]] = []
    jobs = []
    for dataset in ("esc", "real"):
        for feature_set in FEATURE_SETS:
            jobs.append((dataset, "all", feature_set))
    for feature_set in FEATURE_SETS:
        jobs.append(("real", "hotpot_3state", feature_set))

    for dataset, subset, feature_set in jobs:
        for seed in args.seeds:
            print(f"[run] dataset={dataset} subset={subset} feature={feature_set} seed={seed}")
            action_rows.append(
                _run_action_block(
                    dataset,
                    feature_set,
                    seed,
                    frac_train=args.frac_train,
                    objective=args.selection_objective,
                    subset=subset,
                )
            )

    action_summary = _summarize_action(action_rows)
    gate_digest = _load_gate_digest(ROOT / args.gate_report)
    report = {
        "strict_no_leakage": True,
        "note": "Offline component/source-correlation stress tests from logged OESC feature rows; no LLM calls.",
        "seeds": args.seeds,
        "frac_train": args.frac_train,
        "selection_objective": args.selection_objective,
        "action_summary": action_summary,
        "gate_digest": gate_digest,
        "per_seed_action": action_rows,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ROOT / args.markdown_out
    _write_markdown(action_summary, gate_digest, md)

    tex = ROOT / args.latex_out
    tex.parent.mkdir(parents=True, exist_ok=True)
    _write_latex(action_summary, tex)

    print(md.read_text(encoding="utf-8"))
    print(f"JSON -> {out}")
    print(f"Markdown -> {md}")
    print(f"LaTeX -> {tex}")


if __name__ == "__main__":
    main()
