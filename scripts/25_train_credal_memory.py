"""Train/apply a credal calibrator from logged OESC features.

This trains a transparent calibrator over credal-set geometry.
It uses no LLM calls.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import warnings
from collections import defaultdict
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

# NumPy 2.0 + macOS Accelerate can emit spurious floating-point status
# warnings from sklearn's internal matmul even when all values stay finite.
# Keep every other RuntimeWarning visible.
warnings.filterwarnings(
    "ignore",
    message=r"(divide by zero|overflow|invalid value) encountered in matmul",
    category=RuntimeWarning,
    module=r"sklearn\..*",
)

from oesc_rag.controller.credal_controller import CredalMemoryController, credal_vector  # noqa: E402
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


ANSWER_STATE_IDX = list(STATE_LABELS).index("sufficient")
ABSTAIN_STATE_IDX = list(STATE_LABELS).index("unanswerable")
UNDERSPECIFIED_STATE_IDX = list(STATE_LABELS).index("underspecified")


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


def _selection_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    objective: str,
    far_weight: float,
    unr_weight: float,
) -> dict[str, float]:
    acc = float(np.mean(y_pred == y_true)) if len(y_true) else 0.0
    recalls = []
    per_class_recall = {}
    for cls in sorted(set(y_true.tolist())):
        mask = y_true == cls
        recall = float(np.mean(y_pred[mask] == cls)) if np.any(mask) else 0.0
        recalls.append(recall)
        per_class_recall[label_names[cls] if "label_names" in globals() else str(cls)] = recall
    balanced = float(np.mean(recalls)) if recalls else 0.0
    non_answer = y_true != ANSWER_STATE_IDX
    far = float(np.mean(y_pred[non_answer] == ANSWER_STATE_IDX)) if np.any(non_answer) else 0.0
    answer = y_true == ANSWER_STATE_IDX
    unr = float(np.mean(y_pred[answer] != ANSWER_STATE_IDX)) if np.any(answer) else 0.0
    oar = float(np.mean(y_pred[answer] == ABSTAIN_STATE_IDX)) if np.any(answer) else 0.0
    safety = acc - far_weight * far - unr_weight * unr
    closure = acc - far_weight * far - unr_weight * oar
    sufficient_mask = y_true == ANSWER_STATE_IDX
    underspecified_mask = y_true == UNDERSPECIFIED_STATE_IDX
    sufficient_recall = (
        float(np.mean(y_pred[sufficient_mask] == ANSWER_STATE_IDX))
        if np.any(sufficient_mask)
        else 0.0
    )
    underspecified_recall = (
        float(np.mean(y_pred[underspecified_mask] == UNDERSPECIFIED_STATE_IDX))
        if np.any(underspecified_mask)
        else 0.0
    )
    boundary = (
        balanced
        + 0.30 * underspecified_recall
        + 0.20 * sufficient_recall
        - far_weight * far
        - 0.10 * unr
    )
    chosen = {
        "accuracy": acc,
        "balanced": balanced,
        "safety": safety,
        "closure": closure,
        "boundary": boundary,
    }.get(objective, acc)
    return {
        "score": chosen,
        "accuracy": acc,
        "balanced_accuracy": balanced,
        "false_answer_rate": far,
        "unnecessary_nonanswer_rate": unr,
        "over_abstention_rate": oar,
        "safety_score": safety,
        "closure_score": closure,
        "boundary_score": boundary,
        "sufficient_recall": sufficient_recall,
        "underspecified_recall": underspecified_recall,
    }


def _previous_features(row: dict) -> StateFeatures | None:
    rounds = row.get("rounds") or []
    for rr in reversed(rounds[:-1]):
        if rr.get("features"):
            return StateFeatures(**rr["features"])
    return None


def _round_idx(row: dict) -> int:
    rounds = row.get("rounds") or []
    return int(rounds[-1].get("round_idx", 0)) if rounds else 0


def _num_claims(row: dict) -> int:
    return sum(len(a.get("claims", [])) for a in row.get("candidate_answers", []))


def _result(row: dict) -> PipelineResult:
    feats = StateFeatures(**row["features"])
    cands = []
    for a in row.get("candidate_answers", []):
        cands.append(
            CandidateAnswer(
                answer_text=a.get("answer_text", ""),
                claims=[Claim(**c) for c in a.get("claims", [])],
                confidence=a.get("confidence", 0.0),
                evidence_view_idx=a.get("evidence_view_idx", 0),
                missing_info=a.get("missing_info"),
            )
        )
    rounds = []
    for rd in row.get("rounds") or []:
        rounds.append(
            RetrievalRound(
                round_idx=rd.get("round_idx", 0),
                queries=rd.get("queries", []),
                new_doc_ids=rd.get("new_doc_ids", []),
                state=rd.get("state", ""),
                action=rd.get("action", ""),
                features=StateFeatures(**rd["features"]) if rd.get("features") else feats,
                llm_calls=rd.get("llm_calls", 0),
            )
        )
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--source-results", default="data/results/oesc_full_rule.json")
    ap.add_argument("--out-results", default="data/results/oesc_full_credal.json")
    ap.add_argument("--memory-out", default="data/models/credal_memory.json")
    ap.add_argument("--report", default="data/results/credal_memory_report.json")
    ap.add_argument("--split-report", default=None)
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-split", choices=["test", "all"], default="test")
    ap.add_argument("--calibrator", choices=["memory", "logistic", "linear", "lda", "kernel", "auto"], default="memory")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--tune-k", default=None, help="Comma-separated k values tuned by train-only leave-one-out accuracy.")
    ap.add_argument("--tune-c", default="0.03,0.1,0.3,1,3,10", help="Comma-separated C values for train-only CV.")
    ap.add_argument("--tune-gamma", default="scale,0.03,0.1,0.3,1", help="Comma-separated gamma values for train-only kernel CV.")
    ap.add_argument("--selection-objective", choices=["accuracy", "balanced", "safety", "closure", "boundary"], default="accuracy")
    ap.add_argument("--far-weight", type=float, default=0.5)
    ap.add_argument("--unr-weight", type=float, default=0.2)
    args = ap.parse_args()

    samples = {s.id: s for s in load_benchmark(args.benchmark)}
    with open(args.source_results, "r", encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "features" in r and r.get("sample_id") in samples]
    row_ids = {r["sample_id"] for r in rows}
    split_samples = {sid: s for sid, s in samples.items() if sid in row_ids}
    train_ids, test_ids = _stratified_split(split_samples, args.frac_train, args.seed)

    vectors = []
    labels = []
    train_vectors = []
    train_labels = []
    for row in rows:
        sample = samples[row["sample_id"]]
        vec = credal_vector(
            StateFeatures(**row["features"]),
            previous_features=_previous_features(row),
            time_sensitive=is_time_sensitive(sample.question),
        )
        vectors.append(vec)
        labels.append(sample.gold_state)
        if row["sample_id"] in train_ids:
            train_vectors.append(vec)
            train_labels.append(sample.gold_state)

    label_names = list(STATE_LABELS)
    label_to_idx = {s: i for i, s in enumerate(label_names)}
    selected_k = args.k
    selected_c = None
    k_report = {}
    if args.calibrator == "memory" and args.tune_k:
        candidates = [int(k.strip()) for k in args.tune_k.split(",") if k.strip()]
        best_score = -1e9
        for k in candidates:
            correct = 0
            total = 0
            for i, (vec, label) in enumerate(zip(train_vectors, train_labels)):
                loo_vectors = train_vectors[:i] + train_vectors[i + 1:]
                loo_labels = train_labels[:i] + train_labels[i + 1:]
                if not loo_vectors:
                    continue
                loo = CredalMemoryController(k=k)
                loo.fit(loo_vectors, loo_labels)
                pred = loo.predict_vector(vec)
                correct += int(pred == label)
                total += 1
            acc = correct / total if total else 0.0
            k_report[str(k)] = acc
            if acc > best_score:
                best_score = acc
                selected_k = k

    predictor = None
    model_report = {}
    if args.calibrator == "memory":
        memory = CredalMemoryController(k=selected_k)
        memory.fit(train_vectors, train_labels)
        memory.save(args.memory_out)
        predictor = memory
    else:
        Xtr = np.asarray(train_vectors, dtype=float)
        ytr = np.asarray([label_to_idx[y] for y in train_labels], dtype=int)
        if not np.all(np.isfinite(Xtr)):
            raise ValueError("non-finite credal calibrator training matrix")
        cv_report = {}
        best_score = -1e9
        candidates = [float(c.strip()) for c in args.tune_c.split(",") if c.strip()]
        n_splits = min(5, min(int(np.sum(ytr == cls)) for cls in sorted(set(ytr))))
        selected_gamma = None
        selected_params = {}
        selected_family = args.calibrator

        gamma_candidates: list[str | float] = []
        for gamma_raw in args.tune_gamma.split(","):
            gamma_raw = gamma_raw.strip()
            if not gamma_raw:
                continue
            gamma_candidates.append(gamma_raw if gamma_raw == "scale" else float(gamma_raw))

        def make_estimator(family: str, c: float | None = None, gamma: str | float | None = None):
            if family == "logistic":
                return make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=3000,
                        C=c or 1.0,
                        class_weight="balanced",
                        random_state=args.seed,
                        solver="lbfgs",
                    ),
                )
            if family == "linear":
                return make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=c or 1.0,
                        kernel="linear",
                        class_weight="balanced",
                        random_state=args.seed,
                    ),
                )
            if family == "kernel":
                return make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=c or 1.0,
                        gamma=gamma or "scale",
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=args.seed,
                    ),
                )
            if family == "lda":
                return make_pipeline(
                    StandardScaler(),
                    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                )
            raise ValueError(f"unknown credal calibrator family: {family}")

        specs: list[tuple[str, float | None, str | float | None]] = []
        if args.calibrator == "auto":
            specs.append(("lda", None, None))
            for c in candidates:
                specs.append(("logistic", c, None))
                for gamma in gamma_candidates:
                    specs.append(("kernel", c, gamma))
        elif args.calibrator == "lda":
            specs.append(("lda", None, None))
        elif args.calibrator in {"logistic", "linear"}:
            specs.extend((args.calibrator, c, None) for c in candidates)
        else:
            for c in candidates:
                for gamma in gamma_candidates:
                    specs.append(("kernel", c, gamma))

        for family, c, gamma in specs:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
            preds = np.zeros_like(ytr)
            for tr_idx, val_idx in skf.split(Xtr, ytr):
                clf = make_estimator(family, c, gamma)
                clf.fit(Xtr[tr_idx], ytr[tr_idx])
                preds[val_idx] = clf.predict(Xtr[val_idx])
            metrics = _selection_score(
                ytr,
                preds,
                objective=args.selection_objective,
                far_weight=args.far_weight,
                unr_weight=args.unr_weight,
            )
            key = family
            if c is not None:
                key += f":C={c}"
            if gamma is not None:
                key += f",gamma={gamma}"
            cv_report[key] = metrics
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                selected_family = family
                selected_c = c
                selected_gamma = gamma
                selected_params = {"family": family}
                if c is not None:
                    selected_params["C"] = c
                if gamma is not None:
                    selected_params["gamma"] = gamma

        predictor = make_estimator(selected_family, selected_c, selected_gamma)
        predictor.fit(Xtr, ytr)
        Path(args.memory_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.memory_out, "wb") as f:
            pickle.dump(
                {
                    "calibrator": f"credal-{args.calibrator}",
                    "model": predictor,
                    "label_names": label_names,
                    "selected_c": selected_c,
                    "selected_gamma": selected_gamma,
                    "selected_family": selected_family,
                    "selected_params": selected_params,
                    "train_cv_score": best_score,
                    "selection_objective": args.selection_objective,
                    "far_weight": args.far_weight,
                    "unr_weight": args.unr_weight,
                    "cv_tuning": cv_report,
                },
                f,
            )
        model_report = {
            "selected_gamma": selected_gamma,
            "selected_family": selected_family,
            "selected_params": selected_params,
            "train_cv_score": best_score,
            "selection_objective": args.selection_objective,
            "far_weight": args.far_weight,
            "unr_weight": args.unr_weight,
            "cv_tuning": cv_report,
        }

    eval_ids = test_ids if args.eval_split == "test" else row_ids
    out_rows = [copy.deepcopy(r) for r in rows if r["sample_id"] in eval_ids]
    results = []
    for row in out_rows:
        sample = samples[row["sample_id"]]
        features = StateFeatures(**row["features"])
        previous = _previous_features(row)
        if args.calibrator == "memory":
            state = predictor.predict(
                features,
                previous_features=previous,
                time_sensitive=is_time_sensitive(sample.question),
                num_claims=_num_claims(row),
                round_idx=_round_idx(row),
            )
        else:
            vec = np.asarray(
                credal_vector(
                    features,
                    previous_features=previous,
                    time_sensitive=is_time_sensitive(sample.question),
                ),
                dtype=float,
            ).reshape(1, -1)
            state = label_names[int(predictor.predict(vec)[0])]
        row["predicted_state"] = state
        row["predicted_action"] = STATE_TO_ACTION.get(state, "abstain")
        row.setdefault("metadata", {})["controller"] = "credal-calibrator"
        row["metadata"]["credal_calibrator"] = args.calibrator
        row["metadata"]["strict_no_leakage"] = True
        row["metadata"]["train_size"] = len(train_ids)
        row["metadata"]["test_size"] = len(test_ids)
        row["metadata"]["eval_split"] = args.eval_split
        row["metadata"]["credal_memory_path"] = args.memory_out
        results.append(_result(row))

    eval_samples = {sid: samples[sid] for sid in eval_ids}
    summary = summarize(results, eval_samples)
    Path(args.out_results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_results, "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "memory_path": args.memory_out,
                "calibrator": args.calibrator,
                "k": selected_k,
                "selected_c": selected_c,
                **model_report,
                "k_tuning": k_report,
                "strict_no_leakage": True,
                "selection_objective": args.selection_objective,
                "far_weight": args.far_weight,
                "unr_weight": args.unr_weight,
                "frac_train": args.frac_train,
                "seed": args.seed,
                "n_train": len(train_ids),
                "n_test": len(test_ids),
                "eval_split": args.eval_split,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    split_report = args.split_report
    if split_report is None:
        split_report = str(Path(args.report).with_name(Path(args.report).stem + "_split.json"))
    with open(split_report, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_ids": sorted(train_ids),
                "test_ids": sorted(test_ids),
                "frac_train": args.frac_train,
                "seed": args.seed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "Credal {} no-leakage: train={} test={} eval={} k={} C={} ActionAcc={:.3f} FAR={:.3f} OAR={:.3f} Utility={:.3f}".format(
            args.calibrator,
            len(train_ids),
            len(test_ids),
            len(out_rows),
            selected_k,
            selected_c,
            summary["action_accuracy"],
            summary["false_answer_rate"],
            summary["over_abstention_rate"],
            summary.get("cost_adjusted_utility", 0.0),
        )
    )
    print(f"Model -> {args.memory_out}")
    print(f"Results -> {args.out_results}")
    print(f"Report -> {args.report}")
    print(f"Split -> {split_report}")


if __name__ == "__main__":
    main()
