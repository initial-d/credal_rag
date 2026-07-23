"""Run strict no-leakage credal experiments across seeds/objectives.

Each seed performs its own stratified train/test split. Model family and
hyperparameters are selected only by train-fold CV inside
``25_train_credal_memory.py``; this wrapper only aggregates held-out test
reports after those choices have been made.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "esc": {
        "benchmark": "data/benchmark/samples_full.json",
        "source_results": "data/results/oesc_full_rule.json",
        "results_dir": "data/results/multiseed/esc",
        "models_dir": "data/models/multiseed/esc",
    },
    "real": {
        "benchmark": "data/benchmark/oesc_real.json",
        "source_results": "data/results/real/oesc_full_rule.json",
        "results_dir": "data/results/multiseed/real",
        "models_dir": "data/models/multiseed/real",
    },
    "esc-boundary": {
        "benchmark": "data/benchmark/samples_full.json",
        "source_results": "data/results/oesc_full_rule_boundary.json",
        "results_dir": "data/results/multiseed/esc_boundary",
        "models_dir": "data/models/multiseed/esc_boundary",
    },
    "real-boundary": {
        "benchmark": "data/benchmark/oesc_real.json",
        "source_results": "data/results/real/oesc_full_rule_boundary.json",
        "results_dir": "data/results/multiseed/real_boundary",
        "models_dir": "data/models/multiseed/real_boundary",
    },
}

METRICS = [
    "action_accuracy",
    "false_answer_rate",
    "over_abstention_rate",
    "unsupported_claim_rate",
    "correct_supported_answer_rate",
    "closure_recall",
    "clarification_trigger_accuracy",
    "freshness_detection_accuracy",
    "cost_adjusted_utility",
]


def _stats(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = statistics.mean(values) if values else 0.0
    std = statistics.stdev(values) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_low": mean - 1.96 * sem,
        "ci95_high": mean + 1.96 * sem,
    }


def _run_one(args: argparse.Namespace, dataset: str, objective: str, seed: int) -> dict:
    spec = DATASETS[dataset]
    result_dir = ROOT / spec["results_dir"]
    model_dir = ROOT / spec["models_dir"]
    if args.run_tag:
        result_dir = result_dir / args.run_tag
        model_dir = model_dir / args.run_tag
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    stem = f"credal_{objective}_seed{seed}"
    report_path = result_dir / f"{stem}_report.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "25_train_credal_memory.py"),
        "--benchmark",
        str(ROOT / spec["benchmark"]),
        "--source-results",
        str(ROOT / spec["source_results"]),
        "--out-results",
        str(result_dir / f"{stem}.json"),
        "--memory-out",
        str(model_dir / f"{stem}.pkl"),
        "--report",
        str(report_path),
        "--split-report",
        str(result_dir / f"{stem}_split.json"),
        "--frac-train",
        str(args.frac_train),
        "--seed",
        str(seed),
        "--eval-split",
        "test",
        "--calibrator",
        args.calibrator,
        "--selection-objective",
        objective,
        "--far-weight",
        str(args.far_weight),
        "--unr-weight",
        str(args.unr_weight),
        "--tune-c",
        args.tune_c,
        "--tune-gamma",
        args.tune_gamma,
    ]
    if args.tune_k:
        cmd.extend(["--tune-k", args.tune_k])

    print(f"[run] dataset={dataset} objective={objective} seed={seed}")
    if not args.reuse or not report_path.exists():
        subprocess.run(cmd, cwd=ROOT, check=True)
    else:
        print(f"[reuse] {report_path}")

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    summary = report["summary"]
    row = {
        "dataset": dataset,
        "objective": objective,
        "seed": seed,
        "n_train": report["n_train"],
        "n_test": report["n_test"],
        "selected_family": report.get("selected_family"),
        "selected_params": report.get("selected_params", {}),
        "train_cv_score": report.get("train_cv_score", 0.0),
        "report": str(report_path.relative_to(ROOT)).replace("\\", "/"),
    }
    for metric in METRICS:
        row[metric] = float(summary.get(metric, 0.0))
    return row


def _summarize(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        out[dataset] = {}
        for objective in sorted({r["objective"] for r in rows if r["dataset"] == dataset}):
            subset = [r for r in rows if r["dataset"] == dataset and r["objective"] == objective]
            metrics = {m: _stats([float(r[m]) for r in subset]) for m in METRICS}
            metrics["train_cv_score"] = _stats([float(r["train_cv_score"]) for r in subset])
            out[dataset][objective] = {
                "n_seeds": len(subset),
                "selected_family_counts": dict(Counter(r["selected_family"] for r in subset)),
                "metrics": metrics,
                "per_seed": subset,
            }
    return out


def _fmt_stat(block: dict[str, float]) -> str:
    return f"{block['mean']:.3f}+/-{block['std']:.3f}"


def _write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# Strict no-leakage credal multiseed",
        "",
        "Each row aggregates held-out test metrics across independent stratified splits. "
        "Within each seed, model family and hyperparameters are selected only by train-CV.",
        "",
        "| Dataset | Objective | Seeds | Family counts | ActionAcc | FAR | OAR | CSAR | Utility | Train-CV |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, by_obj in summary.items():
        for objective, block in by_obj.items():
            metrics = block["metrics"]
            fams = ", ".join(f"{k}:{v}" for k, v in sorted(block["selected_family_counts"].items()))
            lines.append(
                "| {dataset} | {objective} | {seeds} | {fams} | {acc} | {far} | {oar} | {csar} | {util} | {cv} |".format(
                    dataset=dataset,
                    objective=objective,
                    seeds=block["n_seeds"],
                    fams=fams,
                    acc=_fmt_stat(metrics["action_accuracy"]),
                    far=_fmt_stat(metrics["false_answer_rate"]),
                    oar=_fmt_stat(metrics["over_abstention_rate"]),
                    csar=_fmt_stat(metrics["correct_supported_answer_rate"]),
                    util=_fmt_stat(metrics["cost_adjusted_utility"]),
                    cv=_fmt_stat(metrics["train_cv_score"]),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["esc", "real"])
    parser.add_argument("--objectives", nargs="+", choices=["accuracy", "balanced", "safety", "closure", "boundary"], default=["accuracy"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 42])
    parser.add_argument("--frac-train", type=float, default=0.5)
    parser.add_argument("--calibrator", choices=["memory", "logistic", "linear", "lda", "kernel", "auto"], default="auto")
    parser.add_argument("--tune-c", default="0.1,0.3,1,3,10")
    parser.add_argument("--tune-gamma", default="scale,0.01,0.03")
    parser.add_argument("--tune-k", default=None)
    parser.add_argument("--far-weight", type=float, default=0.5)
    parser.add_argument("--unr-weight", type=float, default=0.2)
    parser.add_argument("--reuse", action="store_true", help="Reuse existing per-seed reports when present.")
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional subdirectory tag that keeps an audited rerun separate from earlier reports.",
    )
    parser.add_argument("--out", default="data/results/credal_multiseed_report.json")
    parser.add_argument("--markdown-out", default="data/results/credal_multiseed_report.md")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        for objective in args.objectives:
            for seed in args.seeds:
                rows.append(_run_one(args, dataset, objective, seed))

    summary = {
        "strict_no_leakage": True,
        "frac_train": args.frac_train,
        "calibrator": args.calibrator,
        "objectives": args.objectives,
        "seeds": args.seeds,
        "far_weight": args.far_weight,
        "unr_weight": args.unr_weight,
        "tune_c": args.tune_c,
        "tune_gamma": args.tune_gamma,
        "run_tag": args.run_tag,
        "datasets": _summarize(rows),
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = ROOT / args.markdown_out
    _write_markdown(summary["datasets"], md_path)

    print("\nStrict no-leakage multiseed summary")
    print(md_path.read_text(encoding="utf-8"))
    print(f"JSON -> {out_path}")
    print(f"Markdown -> {md_path}")


if __name__ == "__main__":
    main()
