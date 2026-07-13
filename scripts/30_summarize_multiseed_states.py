"""Summarize per-state precision/recall/F1 across no-leakage seed reports."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _fmt(block: dict[str, float]) -> str:
    return f"{block['mean']:.3f}+/-{block['std']:.3f}"


def _resolve_reports(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        p = Path(pattern)
        if not p.is_absolute():
            p = ROOT / p
        matches = sorted(p.parent.glob(p.name))
        if matches:
            paths.extend(matches)
        elif p.exists():
            paths.append(p)
    return sorted(set(paths))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True, help="Report JSON paths or glob patterns.")
    ap.add_argument("--out", default=None, help="Optional JSON output path.")
    ap.add_argument("--markdown-out", default=None, help="Optional Markdown output path.")
    args = ap.parse_args()

    report_paths = _resolve_reports(args.reports)
    if not report_paths:
        raise SystemExit("No report files matched.")

    reports = []
    for path in report_paths:
        with path.open("r", encoding="utf-8") as f:
            reports.append(json.load(f))

    states = sorted(
        {
            state
            for report in reports
            for state in report["summary"].get("per_class_state", {})
        }
    )
    metrics = ["precision", "recall", "f1"]
    by_state = {}
    for state in states:
        by_state[state] = {}
        for metric in metrics:
            vals = [
                float(report["summary"]["per_class_state"].get(state, {}).get(metric, 0.0))
                for report in reports
            ]
            by_state[state][metric] = _stats(vals)

    headline = {}
    for metric in [
        "action_accuracy",
        "false_answer_rate",
        "over_abstention_rate",
        "closure_recall",
        "clarification_trigger_accuracy",
        "cost_adjusted_utility",
    ]:
        headline[metric] = _stats([float(r["summary"].get(metric, 0.0)) for r in reports])

    out = {
        "n_reports": len(report_paths),
        "reports": [str(p.relative_to(ROOT)).replace("\\", "/") for p in report_paths],
        "headline": headline,
        "per_state": by_state,
    }

    lines = [
        "# Multiseed per-state summary",
        "",
        f"Reports: {len(report_paths)}",
        "",
        "| State | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    for state, block in by_state.items():
        lines.append(
            f"| {state} | {_fmt(block['precision'])} | {_fmt(block['recall'])} | {_fmt(block['f1'])} |"
        )
    lines.extend(
        [
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
    )
    for metric, block in headline.items():
        lines.append(f"| {metric} | {_fmt(block)} |")
    markdown = "\n".join(lines) + "\n"

    if args.out:
        out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.markdown_out:
        md_path = ROOT / args.markdown_out if not Path(args.markdown_out).is_absolute() else Path(args.markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")

    print(markdown)


if __name__ == "__main__":
    main()
