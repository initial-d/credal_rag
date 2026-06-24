"""Evaluate the paired sufficient/missing recovery benchmark.

Reports per-method:
  - initial_f1 / final_f1   (overall + per state)
  - recovery_em / recovery_f1  (P(final correct | initial wrong), on missing)
  - no_harm_f1                  (P(final F1 >= initial F1) on sufficient)
  - hidden_recall_post          (P(hidden doc retrieved in round >=1) on missing)
  - pairwise_control_acc        (suff->answer AND miss->retrieve-more, per pair)
  - avg_llm_calls / avg_rounds  (cost)

These are *recovery* metrics, NOT the action-label metrics of summarize().
A method that always retrieves (always_retrieve) trivially scores 100% on
"recovery" if it answers correctly; the dimension that separates is
no_harm + control + cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.evaluation.recovery_metrics import summarize_recovery  # noqa: E402

# Reuse the result deserializer from 04_evaluate.py
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("_eval04", ROOT / "scripts" / "04_evaluate.py")
_eval04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval04)
_load_results = _eval04._load_results


def _fmt(x, p=3):
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{p}f}"
    return str(x)


def _print_table(rows: list[dict], cols: list[str]) -> None:
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="data/benchmark/recovery_pairs_dev.json")
    p.add_argument("--results-dir", default="data/results/recovery_dev")
    p.add_argument("--out", default="data/results/recovery_dev/report.json")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["vanilla", "always_retrieve", "agentic", "oesc"],
    )
    args = p.parse_args()

    samples = load_benchmark(args.benchmark)
    gold = {s.id: s for s in samples}
    print(f"Loaded {len(samples)} samples; {sum(1 for s in samples if s.gold_state=='sufficient')} sufficient, "
          f"{sum(1 for s in samples if s.gold_state=='missing')} missing")

    rdir = Path(args.results_dir)
    report: dict[str, dict] = {}
    for m in args.methods:
        path = rdir / f"{m}_results.json"
        if not path.exists():
            print(f"[skip] {m}: {path} not found")
            continue
        results = [r for r in _load_results(str(path)) if r.sample_id in gold]
        if not results:
            print(f"[skip] {m}: no matching results")
            continue
        report[m] = summarize_recovery(results, gold)

    # Main table: one row per method
    rows = []
    cols = [
        "method", "n",
        "init_f1_all", "final_f1_all",
        "init_f1_miss", "final_f1_miss",
        "rec_em", "rec_f1",
        "no_harm_f1",
        "hid_rec_post",
        "pair_ctrl_1st", "suff->ans_1st", "miss->ret_1st",
        "calls", "rounds",
    ]
    for m, s in report.items():
        aq = s["answer_quality"]
        rec = s["recovery"]
        nh = s["no_harm"]
        he = s["hidden_evidence"]
        ctrl = s["control"]
        cost = s["cost"]
        rows.append({
            "method": m,
            "n": s["n"],
            "init_f1_all": _fmt(aq.get("__all__", {}).get("initial_f1", 0.0)),
            "final_f1_all": _fmt(aq.get("__all__", {}).get("final_f1", 0.0)),
            "init_f1_miss": _fmt(aq.get("missing", {}).get("initial_f1", 0.0)),
            "final_f1_miss": _fmt(aq.get("missing", {}).get("final_f1", 0.0)),
            "rec_em": _fmt(rec.get("recovery_em", 0.0)),
            "rec_f1": _fmt(rec.get("recovery_f1", 0.0)),
            "no_harm_f1": _fmt(nh.get("no_harm_f1", 0.0)),
            "hid_rec_post": _fmt(he.get("hidden_recall_post", 0.0)),
            "pair_ctrl_1st": _fmt(ctrl.get("pairwise_control_acc_first", 0.0)),
            "suff->ans_1st": _fmt(ctrl.get("suff_to_answer_first", 0.0)),
            "miss->ret_1st": _fmt(ctrl.get("miss_to_retrieve_first", 0.0)),
            "calls": _fmt(cost.get("avg_llm_calls", 0.0), 2),
            "rounds": _fmt(cost.get("avg_rounds", 0.0), 2),
        })

    if rows:
        _print_table(rows, cols)
    else:
        print("No methods to evaluate.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport -> {out_path}")


if __name__ == "__main__":
    main()
