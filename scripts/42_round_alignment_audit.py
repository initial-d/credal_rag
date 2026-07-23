"""Audit round-specific oracle states and action transitions.

This is the reproducibility companion to the matched representation study.
It reuses the exact oracle implemented by script 39 and reports state/action
instance counts plus within-question transitions for each logged backbone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _load_round_module() -> Any:
    path = ROOT / "scripts/39_round_aligned_representation_test.py"
    spec = importlib.util.spec_from_file_location("round_aligned", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _audit(label: str, result_path: str) -> dict[str, Any]:
    module = _load_round_module()
    module.DATASETS["esc"]["results"] = result_path
    examples = module._round_examples("esc", "separated")
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        by_sample[example["sample_id"]].append(example)

    transitions: Counter[str] = Counter()
    changed_questions = 0
    for trajectory in by_sample.values():
        trajectory.sort(key=lambda row: row["round_idx"])
        changed = False
        for left, right in zip(trajectory, trajectory[1:]):
            if left["oracle_state"] != right["oracle_state"]:
                transitions[f"{left['oracle_state']} -> {right['oracle_state']}"] += 1
                changed = True
        changed_questions += int(changed)

    return {
        "label": label,
        "results": result_path,
        "questions": len(by_sample),
        "round_instances": len(examples),
        "state_instances": dict(Counter(row["oracle_state"] for row in examples)),
        "questions_with_gold_transition": changed_questions,
        "transition_counts": dict(transitions),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="label,result-json (repeatable)",
    )
    parser.add_argument("--out", default="data/results/round_aligned/round_alignment_audit.json")
    parser.add_argument("--markdown-out", default="data/results/round_aligned/round_alignment_audit.md")
    args = parser.parse_args()
    specs = args.run or [
        "DeepSeek-v3.2,data/results/round_aligned/deepseek32_esc_minilm.json",
        "DeepSeek-v3,data/results/round_aligned/deepseek3_esc_minilm.json",
    ]
    runs = [_audit(*spec.split(",", 1)) for spec in specs]
    report = {
        "oracle_rule": (
            "Gold state/action is recomputed after each retrieval round from the documents visible by that round. "
            "Missing becomes sufficient once all support is visible; outdated becomes sufficient once fresh evidence "
            "is visible; conflict requires both the supported and conflicting claims; absent support becomes "
            "unanswerable only after no support remains in the accessible pool."
        ),
        "runs": runs,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Round-alignment audit",
        "",
        report["oracle_rule"],
        "",
        "| Backbone | Questions | Round instances | Questions with transition | State-instance counts |",
        "|---|---:|---:|---:|---|",
    ]
    for run in runs:
        counts = ", ".join(f"{key}={value}" for key, value in run["state_instances"].items())
        lines.append(
            f"| {run['label']} | {run['questions']} | {run['round_instances']} | "
            f"{run['questions_with_gold_transition']} | {counts} |"
        )
    lines += ["", "## Transitions", ""]
    for run in runs:
        values = ", ".join(f"{key}: {value}" for key, value in run["transition_counts"].items()) or "none"
        lines.append(f"- **{run['label']}:** {values}")
    markdown = ROOT / args.markdown_out
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
