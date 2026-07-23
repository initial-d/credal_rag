"""Evaluate representations against the evidence state observable at each round.

Legacy action experiments attach the sample's initial perturbation label to the
pipeline's final feature row.  That is temporally misaligned when retrieval has
already exposed hidden support or a fresh document.  This script reconstructs
the oracle state after each logged retrieval round, then compares raw, point,
and credal representations with sample-grouped outer folds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.types import STATE_LABELS  # noqa: E402


def _load_fair_module() -> Any:
    path = ROOT / "scripts/36_fair_representation_and_collisions.py"
    spec = importlib.util.spec_from_file_location("fair_representation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAIR = _load_fair_module()
REPRESENTATIONS = FAIR.REPRESENTATIONS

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


def _oracle_state(sample: Any, seen_ids: set[str]) -> str:
    """State justified by evidence available after the current retrieval."""
    if sample.gold_state == "underspecified":
        return "underspecified"

    supporting = set(sample.supporting_doc_ids)
    pool_ids = {doc.doc_id for doc in sample.evidence_pool}
    fresh = set(sample.fresh_doc_ids)

    if sample.gold_state == "conflicting":
        if sample.conflict_doc is not None:
            conflict_visible = sample.conflict_doc.doc_id in seen_ids
            truth_visible = bool(supporting & seen_ids)
            if conflict_visible and truth_visible:
                return "conflicting"
        elif len(supporting & seen_ids) >= 2:
            return "conflicting"

    if sample.gold_state == "outdated" and fresh:
        if not (fresh & seen_ids):
            return "outdated"
        return "sufficient"

    if supporting and supporting.issubset(seen_ids):
        return "sufficient"
    if supporting and ((supporting & pool_ids) - seen_ids):
        return "missing"
    if not supporting or not (supporting & pool_ids):
        return "unanswerable"
    return "missing"


def _round_examples(dataset: str, expert_mode: str) -> list[dict[str, Any]]:
    spec = DATASETS[dataset]
    samples = {sample.id: sample for sample in load_benchmark(str(ROOT / spec["benchmark"]))}
    rows = json.loads((ROOT / spec["results"]).read_text(encoding="utf-8"))
    examples = []
    for row in rows:
        sid = row.get("sample_id")
        if sid not in samples:
            continue
        seen: set[str] = set()
        history = []
        for round_data in row.get("rounds") or []:
            if not round_data.get("features"):
                continue
            seen.update(round_data.get("new_doc_ids") or [])
            history.append(round_data)
            aligned_row = {
                "sample_id": sid,
                "features": round_data["features"],
                "rounds": list(history),
            }
            geometry = FAIR._geometry(aligned_row, samples[sid], expert_mode)
            examples.append(
                {
                    "sample_id": sid,
                    "round_idx": int(round_data.get("round_idx", len(history) - 1)),
                    "oracle_state": _oracle_state(samples[sid], seen),
                    "logged_state": round_data.get("state"),
                    "geometry": geometry,
                }
            )
    return examples


def _group_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    point_pred: np.ndarray,
    credal_pred: np.ndarray,
    point_score: np.ndarray,
    credal_score: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    safe = y == list(STATE_LABELS).index("sufficient")
    acc_delta = []
    auc_delta = []
    by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([by_group[group] for group in sampled])
        acc_delta.append(float(np.mean(credal_pred[idx] == y[idx]) - np.mean(point_pred[idx] == y[idx])))
        if len(np.unique(safe[idx])) == 2:
            auc_delta.append(float(FAIR._auc(safe[idx], credal_score[idx]) - FAIR._auc(safe[idx], point_score[idx])))

    def summarize(values: list[float]) -> dict[str, float]:
        array = np.asarray(values)
        return {
            "mean": float(array.mean()),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
            "probability_positive": float(np.mean(array > 0)),
        }
    return {"action_accuracy": summarize(acc_delta), "answer_auc": summarize(auc_delta)}


def _evaluate(dataset: str, expert_mode: str, args: argparse.Namespace) -> dict[str, Any]:
    examples = _round_examples(dataset, expert_mode)
    label_to_idx = {state: i for i, state in enumerate(STATE_LABELS)}
    y = np.asarray([label_to_idx[example["oracle_state"]] for example in examples], dtype=int)
    groups = np.asarray([example["sample_id"] for example in examples])
    matrices = {
        representation: np.asarray(
            [FAIR._vector(example["geometry"], representation) for example in examples], dtype=float
        )
        for representation in REPRESENTATIONS
    }
    predictions = {representation: np.zeros(len(examples), dtype=int) for representation in REPRESENTATIONS}
    answer_scores = {representation: np.zeros(len(examples), dtype=float) for representation in REPRESENTATIONS}
    selected_cs = {representation: [] for representation in REPRESENTATIONS}
    cs = [float(value) for value in args.cs.split(",")]
    splitter = StratifiedGroupKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(matrices["raw_signature"], y, groups)):
        for representation, X in matrices.items():
            c = FAIR._select_c(
                X[train_idx], y[train_idx], args.seed + fold, cs, groups[train_idx]
            )
            classifier = FAIR._model(c, args.seed + fold)
            classifier.fit(X[train_idx], y[train_idx])
            predictions[representation][test_idx] = FAIR._predict(classifier, X[test_idx])
            answer_scores[representation][test_idx] = FAIR._safe_probability(classifier, X[test_idx])
            selected_cs[representation].append(c)

    safe = y == label_to_idx["sufficient"]
    metrics = {}
    for representation in REPRESENTATIONS:
        metrics[representation] = {
            "dimensions": int(matrices[representation].shape[1]),
            "action_accuracy": float(np.mean(predictions[representation] == y)),
            "macro_f1": float(f1_score(y, predictions[representation], average="macro", zero_division=0)),
            "answer_auc": FAIR._auc(safe, answer_scores[representation]),
            "selected_c_counts": dict(Counter(str(value) for value in selected_cs[representation])),
        }

    comparisons = {}
    for point, credal in (
        ("raw_dynamic", "credal_dynamic"),
        ("point_static", "credal_static"),
        ("point_static_matched", "credal_static"),
        ("point_dynamic", "credal_dynamic"),
        ("point_dynamic_matched", "credal_dynamic"),
    ):
        comparisons[f"{point}_vs_{credal}"] = _group_bootstrap(
            y,
            groups,
            predictions[point],
            predictions[credal],
            answer_scores[point],
            answer_scores[credal],
            args.bootstrap,
            args.seed,
        )
    return {
        "dataset": dataset,
        "expert_mode": expert_mode,
        "n_rounds": len(examples),
        "n_samples": len(set(groups)),
        "oracle_state_counts": dict(Counter(example["oracle_state"] for example in examples)),
        "original_state_counts": dict(Counter(example["logged_state"] for example in examples)),
        "metrics": metrics,
        "comparisons": comparisons,
    }


def _fmt_delta(stats: dict[str, float]) -> str:
    return f"{stats['mean']:+.3f} [{stats['ci95_low']:+.3f}, {stats['ci95_high']:+.3f}]"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Round-aligned representation test",
        "",
        "Oracle labels are reconstructed after each logged retrieval round. Outer folds are grouped by sample ID; bootstrap intervals resample sample trajectories.",
        "",
        "| Dataset | Experts | Rounds / samples | Representation | ActionAcc | Macro-F1 | Answer AUC |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for run in report["runs"]:
        for representation in REPRESENTATIONS:
            metrics = run["metrics"][representation]
            lines.append(
                f"| {run['dataset']} | {run['expert_mode']} | {run['n_rounds']} / {run['n_samples']} | "
                f"{representation} | {metrics['action_accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
                f"{metrics['answer_auc']:.3f} |"
            )
    lines += [
        "",
        "## Group-bootstrap deltas",
        "",
        "| Dataset | Experts | Comparison | Delta ActionAcc [95% CI] | Delta AUC [95% CI] |",
        "|---|---|---|---:|---:|",
    ]
    for run in report["runs"]:
        for comparison, block in run["comparisons"].items():
            lines.append(
                f"| {run['dataset']} | {run['expert_mode']} | {comparison} | "
                f"{_fmt_delta(block['action_accuracy'])} | {_fmt_delta(block['answer_auc'])} |"
            )
    lines += ["", "## Reconstructed state counts", ""]
    for run in report["runs"]:
        lines.append(f"- {run['dataset']} / {run['expert_mode']}: {run['oracle_state_counts']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["esc", "real"])
    ap.add_argument("--esc-results", default=DATASETS["esc"]["results"])
    ap.add_argument("--real-results", default=DATASETS["real"]["results"])
    ap.add_argument("--expert-modes", nargs="+", choices=["controller", "separated"], default=["controller", "separated"])
    ap.add_argument("--outer-folds", type=int, default=6)
    ap.add_argument("--cs", default="0.03,0.1,0.3,1,3,10")
    ap.add_argument("--bootstrap", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20260718)
    ap.add_argument("--out", default="data/results/round_aligned_representation.json")
    ap.add_argument("--markdown-out", default="data/results/round_aligned_representation.md")
    args = ap.parse_args()
    DATASETS["esc"]["results"] = args.esc_results
    DATASETS["real"]["results"] = args.real_results
    runs = []
    for dataset in args.datasets:
        for expert_mode in args.expert_modes:
            print(f"[run] dataset={dataset} experts={expert_mode}")
            runs.append(_evaluate(dataset, expert_mode, args))
    report = {
        "strict_no_leakage": True,
        "temporal_alignment": "oracle state reconstructed after each retrieval round",
        "outer_split": "StratifiedGroupKFold by sample_id",
        "runs": runs,
    }
    out_path = ROOT / args.out
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_markdown(report, md_path)
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
