"""Evaluate ablation runs against the full benchmark.

Loads each ablation_*.json from data/results/, reuses the loader from
scripts/04_evaluate.py so PipelineResult kwargs stay in sync, computes
summary metrics via oesc_rag.evaluation.metrics.summarize, then prints a
delta table vs the oesc-hybrid full run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.metrics import summarize  # noqa: E402


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_full", str(ROOT / "scripts" / "04_evaluate.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--baseline-key", default="oesc-hybrid")
    parser.add_argument(
        "--out", default="data/results/ablation_report.json"
    )
    args = parser.parse_args()

    eval_mod = _load_eval_module()
    _load_results = eval_mod._load_results

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}

    results_dir = Path(args.results_dir)

    # Reference: oesc-hybrid full run.
    ref_path = results_dir / "oesc_full_hybrid.json"
    if not ref_path.exists():
        print(f"[error] reference {ref_path} not found")
        sys.exit(1)
    ref_results = [r for r in _load_results(str(ref_path)) if r.sample_id in gold]
    ref = summarize(ref_results, gold)

    rule_path = results_dir / "oesc_full_rule.json"
    rule_summary = None
    if rule_path.exists():
        rule_results = [
            r for r in _load_results(str(rule_path)) if r.sample_id in gold
        ]
        rule_summary = summarize(rule_results, gold)

    ablations = sorted(
        p for p in results_dir.glob("ablation_*.json")
        if p.name != "ablation_report.json"
    )
    if not ablations:
        print("[error] no ablation_*.json files found")
        sys.exit(1)

    report: dict[str, dict] = {"reference": ref, "ablations": {}}
    rows: list[dict] = []

    metric_cols = [
        ("action_acc", "action_accuracy"),
        ("state_acc", "state_accuracy"),
        ("FAR", "false_answer_rate"),
        ("OAR", "over_abstention_rate"),
        ("UCR", "unsupported_claim_rate"),
        ("CSAR", "correct_supported_answer_rate"),
        ("clar_acc", "clarification_trigger_accuracy"),
        ("fresh_acc", "freshness_detection_accuracy"),
        ("utility", "cost_adjusted_utility"),
    ]

    # Reference rows
    rows.append(
        {
            "ablation": "(ref) oesc-hybrid",
            "n": ref["n"],
            **{
                col: f"{ref.get(key, 0.0):.3f}" for col, key in metric_cols
            },
        }
    )
    if rule_summary is not None:
        rule_row = {"ablation": "(ref) oesc-rule", "n": rule_summary["n"]}
        for col, key in metric_cols:
            v = rule_summary.get(key, 0.0)
            ref_v = ref.get(key, 0.0)
            d = v - ref_v
            sign = "+" if d >= 0 else ""
            rule_row[col] = f"{v:.3f} ({sign}{d:.3f})"
        rows.append(rule_row)

    for path in ablations:
        name = path.stem.replace("ablation_", "")
        results = [r for r in _load_results(str(path)) if r.sample_id in gold]
        if not results:
            print(f"[skip] {name}: 0 matching samples")
            continue
        summary = summarize(results, gold)
        report["ablations"][name] = summary
        row = {"ablation": name, "n": summary["n"]}
        for col, key in metric_cols:
            v = summary.get(key, 0.0)
            ref_v = ref.get(key, 0.0)
            delta = v - ref_v
            sign = "+" if delta >= 0 else ""
            row[col] = f"{v:.3f} ({sign}{delta:.3f})"
        rows.append(row)

    cols = ["ablation", "n"] + [c for c, _ in metric_cols]
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print(" | ".join(c.ljust(widths[c]) for c in cols))
    print("-" * (sum(widths.values()) + 3 * (len(cols) - 1)))
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nAblation report -> {out_path}")

    # Per-state F1 deltas
    ref_pc = ref.get("per_class_state", {})
    for name, summ in report["ablations"].items():
        pc = summ.get("per_class_state", {})
        print(f"\n{name} per-state F1 (Δ vs ref):")
        for cls in sorted(set(list(ref_pc.keys()) + list(pc.keys()))):
            r_f1 = ref_pc.get(cls, {}).get("f1", 0.0)
            a_f1 = pc.get(cls, {}).get("f1", 0.0)
            d = a_f1 - r_f1
            sign = "+" if d >= 0 else ""
            print(f"  {cls:<16} F1={a_f1:.2f} ({sign}{d:.2f})")


if __name__ == "__main__":
    main()
