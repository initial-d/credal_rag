"""Matched, no-leakage ablation of critical-need recall.

The legacy version of this script loaded a nine-feature pickle trained on
all examples.  That model is incompatible with the current eleven-signal
signature and did not satisfy the final split protocol.  This replacement
fits two otherwise identical LDA calibrators on the released training IDs:

* full: the logged critical-need-recall coordinate is retained;
* ablated: that coordinate is reset to its neutral value (1.0) in both the
  current and previous-round features before credal vectorization.

Both models are evaluated once on the same disjoint test IDs.  No benchmark
construction label is exposed to either model; temporal sensitivity is
inferred from visible question text.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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

from oesc_rag.controller.credal_controller import credal_vector  # noqa: E402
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


def _features(data: dict, ablate: bool) -> StateFeatures:
    values = dict(data)
    if ablate:
        values["critical_need_recall"] = 1.0
    return StateFeatures(**values)


def _previous_features(row: dict, ablate: bool) -> StateFeatures | None:
    rounds = row.get("rounds") or []
    for round_data in reversed(rounds[:-1]):
        if round_data.get("features"):
            return _features(round_data["features"], ablate)
    return None


def _vector(row: dict, question: str, ablate: bool) -> list[float]:
    return credal_vector(
        _features(row["features"], ablate),
        previous_features=_previous_features(row, ablate),
        time_sensitive=is_time_sensitive(question),
    )


def _result(row: dict, ablate: bool) -> PipelineResult:
    features = _features(row["features"], ablate)
    candidates = [
        CandidateAnswer(
            answer_text=answer.get("answer_text", ""),
            claims=[Claim(**claim) for claim in answer.get("claims", [])],
            confidence=answer.get("confidence", 0.0),
            evidence_view_idx=answer.get("evidence_view_idx", 0),
            missing_info=answer.get("missing_info"),
        )
        for answer in row.get("candidate_answers", [])
    ]
    rounds = [
        RetrievalRound(
            round_idx=round_data.get("round_idx", 0),
            queries=round_data.get("queries", []),
            new_doc_ids=round_data.get("new_doc_ids", []),
            state=round_data.get("state", ""),
            action=round_data.get("action", ""),
            features=_features(round_data.get("features", row["features"]), ablate),
            llm_calls=round_data.get("llm_calls", 0),
        )
        for round_data in (row.get("rounds") or [])
    ]
    return PipelineResult(
        sample_id=row["sample_id"],
        predicted_state=row["predicted_state"],
        predicted_action=row["predicted_action"],
        features=features,
        candidate_answers=candidates,
        verifications=[ClaimVerification(**item) for item in row.get("verifications", [])],
        information_needs=[InformationNeed(**item) for item in row.get("information_needs", [])],
        final_answer=row.get("final_answer"),
        rounds=rounds,
        cost=row.get("cost") or {},
        method=row.get("method", "oesc-rag"),
        metadata=row.get("metadata", {}),
    )


def _fit_predict(
    rows: list[dict],
    samples: dict,
    train_ids: set[str],
    test_ids: set[str],
    ablate: bool,
) -> tuple[list[dict], dict]:
    label_names = list(STATE_LABELS)
    label_to_index = {label: index for index, label in enumerate(label_names)}
    train_rows = [row for row in rows if row["sample_id"] in train_ids]
    test_rows = [copy.deepcopy(row) for row in rows if row["sample_id"] in test_ids]

    x_train = np.asarray(
        [_vector(row, samples[row["sample_id"]].question, ablate) for row in train_rows],
        dtype=float,
    )
    y_train = np.asarray(
        [label_to_index[samples[row["sample_id"]].gold_state] for row in train_rows],
        dtype=int,
    )
    x_test = np.asarray(
        [_vector(row, samples[row["sample_id"]].question, ablate) for row in test_rows],
        dtype=float,
    )
    if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(x_test)):
        raise ValueError("non-finite value in matched ablation design matrix")

    model = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    for row, prediction in zip(test_rows, predictions):
        state = label_names[int(prediction)]
        row["predicted_state"] = state
        row["predicted_action"] = STATE_TO_ACTION[state]
        row["features"] = _features(row["features"], ablate).to_dict()
        row.setdefault("metadata", {})["controller"] = "matched-lda-ccrit-ablation"
        row["metadata"]["critical_need_recall_ablated"] = ablate
        row["metadata"]["strict_no_leakage"] = True
        row["metadata"]["time_sensitivity_source"] = "question_text_heuristic"

    gold = {sample_id: samples[sample_id] for sample_id in test_ids}
    report = summarize([_result(row, ablate) for row in test_rows], gold)
    return test_rows, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="data/results/observable/oesc_full_rule.json")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--split-file", default="data/results/observable/esc_base_split.json")
    parser.add_argument("--out", default="data/results/observable/ablation_no_ccrit.json")
    parser.add_argument("--report", default="data/results/observable/ablation_no_ccrit_report.json")
    args = parser.parse_args()

    samples = {sample.id: sample for sample in load_benchmark(args.benchmark)}
    with open(args.results, "r", encoding="utf-8") as handle:
        rows = [row for row in json.load(handle) if row.get("sample_id") in samples]
    with open(args.split_file, "r", encoding="utf-8") as handle:
        split = json.load(handle)
    train_ids = set(split["train_ids"])
    test_ids = set(split["test_ids"])
    available = {row["sample_id"] for row in rows}
    train_ids &= available
    test_ids &= available
    if train_ids & test_ids:
        raise ValueError("train/test overlap in split file")

    _, full_report = _fit_predict(rows, samples, train_ids, test_ids, ablate=False)
    ablated_rows, ablated_report = _fit_predict(rows, samples, train_ids, test_ids, ablate=True)
    missing_full = full_report["per_class_state"]["missing"]["f1"]
    missing_ablated = ablated_report["per_class_state"]["missing"]["f1"]

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(ablated_rows, handle, ensure_ascii=False, indent=2)

    report = {
        "protocol": "matched_lda_train_only",
        "strict_no_leakage": True,
        "time_sensitivity_source": "question_text_heuristic",
        "split_file": args.split_file,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "full": full_report,
        "without_critical_need_recall": ablated_report,
        "delta_without_minus_full": {
            "action_accuracy": ablated_report["action_accuracy"] - full_report["action_accuracy"],
            "false_answer_rate": ablated_report["false_answer_rate"] - full_report["false_answer_rate"],
            "missing_f1": missing_ablated - missing_full,
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(
        "Matched -Ccrit: full Act={:.3f} FAR={:.3f} missing-F1={:.3f}; "
        "ablated Act={:.3f} FAR={:.3f} missing-F1={:.3f}".format(
            full_report["action_accuracy"],
            full_report["false_answer_rate"],
            missing_full,
            ablated_report["action_accuracy"],
            ablated_report["false_answer_rate"],
            missing_ablated,
        )
    )
    print(f"Results -> {output}")
    print(f"Report -> {report_path}")


if __name__ == "__main__":
    main()
