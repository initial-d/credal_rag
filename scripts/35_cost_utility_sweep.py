"""Cost-sensitive utility sweep from cached evaluation summaries.

This is an offline sensitivity analysis.  It reuses aggregate metrics from
evaluation_report_full.json and evaluation_report_real.json and varies the
false-answer penalty alpha while keeping the other utility weights fixed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

REPORTS = {
    "ESC-Bench": {
        "report": ROOT / "data/results/evaluation_report_full.json",
        "oesc_override": ROOT / "data/results/observable/esc_base_report.json",
    },
    "OESC-Real": {
        "report": ROOT / "data/results/real/evaluation_report_real.json",
        "oesc_override": ROOT / "data/results/observable/real_base_report.json",
    },
}

METHODS = (
    "oesc-credal",
    "direct-llm",
    "verifier-heuristic",
    "agentic-rag",
    "llm-classifier",
    "vanilla",
)

ALPHAS = (1.0, 1.5, 2.0, 3.0)
BETA = 0.5
GAMMA = 0.01
DELTA = 0.3


def _cost_from_default(row: dict[str, float]) -> float:
    return (
        row["correct_supported_answer_rate"]
        - row["false_answer_rate"]
        - BETA * row["unsupported_claim_rate"]
        - DELTA * row["over_abstention_rate"]
        - row["cost_adjusted_utility"]
    ) / GAMMA


def _base_without_far(row: dict[str, float]) -> float:
    return (
        row["correct_supported_answer_rate"]
        - BETA * row["unsupported_claim_rate"]
        - DELTA * row["over_abstention_rate"]
        - GAMMA * _cost_from_default(row)
    )


def _utility(row: dict[str, float], alpha: float) -> float:
    return _base_without_far(row) - alpha * row["false_answer_rate"]


def _break_even(oesc: dict[str, float], other: dict[str, float]) -> float | None:
    denom = other["false_answer_rate"] - oesc["false_answer_rate"]
    if denom <= 0:
        return None
    return (_base_without_far(other) - _base_without_far(oesc)) / denom


def _fmt(x: float | None) -> str:
    if x is None:
        return "--"
    return f"{x:.2f}"


def main() -> None:
    summary: dict[str, Any] = {
        "weights": {"beta": BETA, "gamma": GAMMA, "delta": DELTA},
        "alphas": list(ALPHAS),
        "datasets": {},
    }
    for dataset, paths in REPORTS.items():
        report = json.loads(paths["report"].read_text(encoding="utf-8"))
        observable = json.loads(paths["oesc_override"].read_text(encoding="utf-8"))["summary"]
        report["oesc-credal"] = observable
        rows = {name: report[name] for name in METHODS if name in report}
        oesc = rows["oesc-credal"]
        summary["datasets"][dataset] = {
            "methods": {
                name: {
                    "far": row["false_answer_rate"],
                    "closure_recall": row["closure_recall"],
                    "avg_llm_calls": _cost_from_default(row),
                    "utilities": {str(a): _utility(row, a) for a in ALPHAS},
                    "break_even_alpha_vs_oesc": _break_even(oesc, row) if name != "oesc-credal" else None,
                }
                for name, row in rows.items()
            }
        }

    out_json = ROOT / "data/results/cost_utility_sweep.json"
    out_md = ROOT / "data/results/cost_utility_sweep.md"
    out_tex = ROOT / "paper/sections/tables/cost_utility_sweep.tex"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Cost-sensitive utility sweep",
        "",
        f"Utility varies false-answer penalty alpha; beta={BETA}, gamma={GAMMA}, delta={DELTA}.",
        "",
        "| Dataset | Method | FAR | Avg calls | U@1.0 | U@1.5 | U@2.0 | U@3.0 | alpha where OESC catches up |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label = {
        "oesc-credal": "Calibrated OESC",
        "direct-llm": "Direct-LLM",
        "verifier-heuristic": "Verifier+Heuristic",
        "agentic-rag": "Agentic (FLARE)",
        "llm-classifier": "LLM-as-Classifier",
        "vanilla": "Vanilla RAG",
    }
    for dataset, block in summary["datasets"].items():
        for name in METHODS:
            if name not in block["methods"]:
                continue
            row = block["methods"][name]
            lines.append(
                f"| {dataset} | {label[name]} | {row['far']:.3f} | {row['avg_llm_calls']:.1f} | "
                f"{row['utilities']['1.0']:.3f} | {row['utilities']['1.5']:.3f} | "
                f"{row['utilities']['2.0']:.3f} | {row['utilities']['3.0']:.3f} | "
                f"{_fmt(row['break_even_alpha_vs_oesc'])} |"
            )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\linewidth,center}",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Data} & \textbf{Method} & \textbf{FAR} & \textbf{Calls} & \textbf{$U_{\alpha=1}$} & \textbf{$U_{\alpha=1.5}$} & \textbf{$U_{\alpha=2}$} & \textbf{$U_{\alpha=3}$} & \textbf{OESC wins at $\alpha>$} \\",
        r"\midrule",
    ]
    for dataset, block in summary["datasets"].items():
        first = True
        for name in ("oesc-credal", "direct-llm", "verifier-heuristic"):
            row = block["methods"][name]
            data = dataset if first else ""
            first = False
            tex.append(
                f"{data} & {label[name]} & {row['far']:.3f} & {row['avg_llm_calls']:.1f} & "
                f"{row['utilities']['1.0']:.3f} & {row['utilities']['1.5']:.3f} & "
                f"{row['utilities']['2.0']:.3f} & {row['utilities']['3.0']:.3f} & "
                f"{_fmt(row['break_even_alpha_vs_oesc'])} \\\\"
            )
        if dataset != list(summary["datasets"])[-1]:
            tex.append(r"\midrule")
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\caption{\textbf{Cost-sensitive utility sweep.}",
            r"Only the false-answer penalty $\alpha$ is varied; unsupported-claim,",
            r"call-cost, and over-abstention weights remain fixed at",
            r"$(\beta,\gamma,\delta)=(0.5,0.01,0.3)$.  The final column gives",
            r"the false-answer penalty above which calibrated OESC exceeds the",
            r"corresponding answer-eager baseline on the same aggregate metrics.}",
            r"\label{tab:cost-sweep}",
            r"\end{table}",
        ]
    )
    out_tex.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"JSON -> {out_json}")
    print(f"Markdown -> {out_md}")
    print(f"LaTeX -> {out_tex}")


if __name__ == "__main__":
    main()
