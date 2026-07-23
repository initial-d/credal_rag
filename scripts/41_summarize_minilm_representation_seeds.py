"""Summarize the strict grouped point-versus-credal MiniLM experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43, 71, 101)
METRICS = ("action_accuracy", "macro_f1", "answer_auc")


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)),
    }


def _load_backbone(label: str, pattern: str) -> dict:
    rows = []
    for seed in SEEDS:
        path = ROOT / pattern.format(seed=seed)
        run = json.loads(path.read_text(encoding="utf-8"))["runs"][0]
        rows.append((seed, run))

    result = {"backbone": label, "seeds": list(SEEDS), "representations": {}, "comparisons": {}}
    for representation in (
        "raw_dynamic",
        "point_static",
        "point_static_matched",
        "credal_static",
        "point_dynamic",
        "point_dynamic_matched",
        "credal_dynamic",
    ):
        result["representations"][representation] = {
            metric: _summary([run["metrics"][representation][metric] for _, run in rows])
            for metric in METRICS
        }

    for point, credal in (
        ("point_static", "credal_static"),
        ("point_static_matched", "credal_static"),
        ("point_dynamic", "credal_dynamic"),
        ("point_dynamic_matched", "credal_dynamic"),
    ):
        key = f"{point}_vs_{credal}"
        action_deltas = [
            run["metrics"][credal]["action_accuracy"] - run["metrics"][point]["action_accuracy"]
            for _, run in rows
        ]
        auc_deltas = [
            run["metrics"][credal]["answer_auc"] - run["metrics"][point]["answer_auc"]
            for _, run in rows
        ]
        intervals = [run["comparisons"][key]["action_accuracy"] for _, run in rows]
        result["comparisons"][key] = {
            "action_delta": _summary(action_deltas),
            "auc_delta": _summary(auc_deltas),
            "positive_action_seeds": int(sum(value > 0 for value in action_deltas)),
            "significant_positive_action_seeds": int(sum(x["ci95_low"] > 0 for x in intervals)),
        }
    return result


def _cell(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3f} ± {stats['sample_sd']:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/results/round_aligned/minilm_multibackbone_summary.json")
    parser.add_argument("--markdown-out", default="data/results/round_aligned/minilm_multibackbone_summary.md")
    args = parser.parse_args()

    backbones = [
        _load_backbone("DeepSeek-v3.2", "data/results/round_aligned/esc_minilm_seed{seed}.json"),
        _load_backbone("DeepSeek-v3", "data/results/round_aligned/deepseek3_esc_minilm_seed{seed}.json"),
    ]
    report = {
        "protocol": "round-aligned grouped nested CV; five fixed split seeds",
        "seeds": list(SEEDS),
        "backbones": backbones,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# MiniLM matched representation comparison",
        "",
        "All values are mean ± sample SD over five grouped nested-CV split seeds.",
        "",
        "| Backbone | Form | Point center | Point capacity-match | Credal | Delta vs center | Delta vs capacity | Capacity positive / significant seeds |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in backbones:
        reps = item["representations"]
        for form in ("static", "dynamic"):
            center_key = f"point_{form}"
            matched_key = f"point_{form}_matched"
            credal_key = f"credal_{form}"
            center = item["comparisons"][f"{center_key}_vs_{credal_key}"]
            matched = item["comparisons"][f"{matched_key}_vs_{credal_key}"]
            lines.append(
                f"| {item['backbone']} | {form} | {_cell(reps[center_key]['action_accuracy'])} | "
                f"{_cell(reps[matched_key]['action_accuracy'])} | {_cell(reps[credal_key]['action_accuracy'])} | "
                f"{center['action_delta']['mean']:+.3f} | {matched['action_delta']['mean']:+.3f} | "
                f"{matched['positive_action_seeds']}/5 / {matched['significant_positive_action_seeds']}/5 |"
            )
    lines += [
        "",
        "| Backbone | Point static AUC | Credal static AUC | Delta | Point dynamic AUC | Credal dynamic AUC | Delta | Raw dynamic ActionAcc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in backbones:
        reps = item["representations"]
        static = item["comparisons"]["point_static_vs_credal_static"]
        dynamic = item["comparisons"]["point_dynamic_vs_credal_dynamic"]
        lines.append(
            f"| {item['backbone']} | {_cell(reps['point_static']['answer_auc'])} | "
            f"{_cell(reps['credal_static']['answer_auc'])} | {static['auc_delta']['mean']:+.3f} | "
            f"{_cell(reps['point_dynamic']['answer_auc'])} | {_cell(reps['credal_dynamic']['answer_auc'])} | "
            f"{dynamic['auc_delta']['mean']:+.3f} | {_cell(reps['raw_dynamic']['action_accuracy'])} |"
        )
    markdown = ROOT / args.markdown_out
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
