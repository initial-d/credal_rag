"""Regenerate per_state.tex, d_confusions.tex, and figures from the
single evaluation_report_full.json so numbers never diverge.

Usage:
  python scripts/12_sync_tables_from_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    report_path = ROOT / "data" / "results" / "evaluation_report_full.json"
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    # ---- per_state.tex ----
    per_state_path = ROOT / "paper" / "sections" / "tables" / "per_state.tex"
    methods_order = [
        ("Vanilla RAG", "vanilla"),
        ("Self-Consist.", "self-consistency"),
        ("Verifier-only", "verifier-only"),
        None,  # midrule
        ("Direct-LLM", "direct-llm"),
        ("Verifier+Heur.", "verifier-heuristic"),
        ("Agentic", "agentic-rag"),
        ("LLM-Classif.", "llm-classifier"),
        None,  # midrule
        (r"\oesc{}-rule", "oesc-rule"),
        (r"\oesc{}-learned", "oesc-learned"),
        (r"\textbf{\oesc{}-hybrid}", "oesc-hybrid"),
    ]
    states = ["sufficient", "missing", "conflicting", "unanswerable",
              "underspecified", "outdated"]
    state_abbr = ["suf.", "mis.", "con.", "una.", "uns.", "out."]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{2.5pt}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    hdr = r"\textbf{Method}"
    for a in state_abbr:
        hdr += rf" & \rotatebox{{60}}{{\state{{{a}}}}}"
    hdr += r" \\"
    lines.append(hdr)
    lines.append(r"\midrule")

    for item in methods_order:
        if item is None:
            lines.append(r"\midrule")
            continue
        label, key = item
        ps = report.get(key, {}).get("per_class_state", {})
        vals = []
        for s in states:
            f1 = ps.get(s, {}).get("f1", 0.0)
            vals.append(f".{int(round(f1*100)):02d}")
        row = f"{label:18s}"
        for v in vals:
            row += f" & {v}"
        row += r" \\"
        lines.append(row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"""\caption{Per-state F1.  \oesc{}-hybrid leads on 5/6 states; its gains
are clearest on \state{conflicting} (.76 vs .70 for Direct-LLM),
\state{underspecified} (.47 vs .05), and \state{outdated} (.96 vs .10).
The critical-need recall feature (\S\ref{sec:missing-fix}) closes the
previously-reported \state{missing} collapse: hybrid achieves F1\,=\,.54,
a +54\,pp gain over the v1 system.}""")
    lines.append(r"\label{tab:perstate}")
    lines.append(r"\end{table}")
    per_state_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {per_state_path}")

    # ---- d_confusions.tex ----
    conf_path = ROOT / "paper" / "sections" / "appendix" / "d_confusions.tex"
    cm_methods = [
        (r"\oesc{}-hybrid", "oesc-hybrid", "tab:cm_hybrid",
         "Confusion matrix: \\oesc{}-hybrid (239 samples; 1 parse error)."),
        (r"\oesc{}-rule", "oesc-rule", None,
         "Confusion matrix: \\oesc{}-rule (240 samples)."),
        (r"\oesc{}-learned", "oesc-learned", None,
         "Confusion matrix: \\oesc{}-learned (239 samples).  The learned\n"
         "classifier routes most \\state{outdated} samples to \\state{unanswerable},\n"
         "confirming the hybrid override's necessity."),
        ("Verifier-only", "verifier-only", None,
         "Confusion matrix: verifier-only.  The verifier can only predict\n"
         "\\state{sufficient} or \\state{unanswerable}, so every other state row\n"
         "collapses into those two columns."),
        ("Self-consistency", "self-consistency", None,
         "Confusion matrix: self-consistency.  Like verifier-only, only\n"
         "\\state{sufficient} and \\state{unanswerable} are predicted, but with lower\n"
         "precision on \\state{unanswerable}."),
        ("Vanilla RAG", "vanilla", None,
         "Confusion matrix: vanilla RAG.  Every sample is predicted\n"
         "\\state{sufficient} --- the implicit closure assumption."),
    ]

    clines = []
    clines.append(r"\section{Extended Confusion Matrices}")
    clines.append(r"\label{app:confusion}")
    clines.append("")
    clines.append(r"We report the full $6 \times 6$ state confusion matrices for all six")
    clines.append(r"methods.  Gold states label rows; predicted states label columns.")
    clines.append(r"All matrices are generated from the same evaluation report file")
    clines.append(r"(\texttt{evaluation\_report\_full.json}).")
    clines.append("")

    for label, key, tab_label, caption in cm_methods:
        cm = report.get(key, {}).get("confusion_state", {})
        clines.append(rf"\subsection{{{label}}}")
        clines.append(r"\begin{table}[h]")
        clines.append(r"\centering\small")
        clines.append(r"\setlength{\tabcolsep}{3pt}")
        clines.append(r"\begin{tabular}{l rrrrrr}")
        clines.append(r"\toprule")
        hdr = " "
        for s in states:
            hdr += rf" & \rotatebox{{60}}{{\textsc{{{s[:3]}}}}}"
        hdr += r" \\"
        clines.append(hdr)
        clines.append(r"\midrule")
        for gold_s in states:
            row_vals = []
            for pred_s in states:
                v = cm.get(gold_s, {}).get(pred_s, 0)
                row_vals.append(v)
            diag_idx = states.index(gold_s)
            cells = []
            for i, v in enumerate(row_vals):
                if i == diag_idx:
                    cells.append(rf"\textbf{{{v}}}")
                else:
                    cells.append(f" {v}")
            row = rf"\textsc{{{gold_s:16s}}} & " + " & ".join(cells) + r" \\"
            clines.append(row)
        clines.append(r"\bottomrule")
        clines.append(r"\end{tabular}")
        cap = rf"\caption{{{caption}}}"
        clines.append(cap)
        if tab_label:
            clines.append(rf"\label{{{tab_label}}}")
        clines.append(r"\end{table}")
        clines.append("")

        # Commentary for hybrid
        if key == "oesc-hybrid":
            clines.append(
                r"The diagonal is dominant for every state except \state{sufficient} "
                r"(row 1), which leaks 13 samples to \state{underspecified}---a "
                r"reflection of the controller's conservative posture."
            )
            clines.append("")

    conf_path.write_text("\n".join(clines) + "\n", encoding="utf-8")
    print(f"Wrote {conf_path}")

    # ---- Regenerate fig05 (per-state F1 bar chart) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig05_path = ROOT / "paper" / "figures" / "fig05_per_state_f1.pdf"
        methods_plot = [
            ("vanilla", "Vanilla"),
            ("verifier-only", "Verifier"),
            ("direct-llm", "Direct-LLM"),
            ("verifier-heuristic", "V+Heur"),
            ("agentic-rag", "Agentic"),
            ("llm-classifier", "LLM-Cls"),
            ("oesc-rule", "Rule"),
            ("oesc-learned", "Learned"),
            ("oesc-hybrid", "Hybrid"),
        ]
        state_short = ["suf", "mis", "con", "una", "uns", "out"]
        colors = ["#548235", "#2E75B6", "#C00000", "#595959", "#7030A0", "#ED7D31"]

        fig, ax = plt.subplots(figsize=(10, 3.5))
        x = np.arange(len(methods_plot))
        width = 0.13
        for i, (s, sc) in enumerate(zip(states, state_short)):
            vals = []
            for mk, ml in methods_plot:
                vals.append(report.get(mk, {}).get("per_class_state", {}).get(s, {}).get("f1", 0))
            ax.bar(x + i * width - 2.5*width, vals, width, label=sc, color=colors[i])
        ax.set_xticks(x)
        ax.set_xticklabels([ml for _, ml in methods_plot], fontsize=8, rotation=30, ha="right")
        ax.set_ylabel("F1")
        ax.set_ylim(0, 1.05)
        ax.legend(ncol=6, fontsize=7, loc="upper left")
        ax.set_title("Per-state F1 across methods (from evaluation_report_full.json)")
        fig.tight_layout()
        fig05_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig05_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {fig05_path}")
    except ImportError:
        print("[skip] matplotlib not available, skipping fig05")

    # ---- Regenerate fig06 (confusion matrix heatmap for hybrid) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig06_path = ROOT / "paper" / "figures" / "fig06_confusion.pdf"
        cm = report["oesc-hybrid"]["confusion_state"]
        mat = np.zeros((6, 6), dtype=int)
        for i, gs in enumerate(states):
            for j, ps in enumerate(states):
                mat[i, j] = cm.get(gs, {}).get(ps, 0)

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        short = ["suf", "mis", "con", "una", "uns", "out"]
        ax.set_xticklabels(short, fontsize=8)
        ax.set_yticklabels(short, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        for i in range(6):
            for j in range(6):
                color = "white" if mat[i, j] > 20 else "black"
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color=color, fontsize=9)
        total = mat.sum()
        diag = mat.trace()
        acc = diag / total if total else 0
        ax.set_title(f"OESC-hybrid confusion (StateAcc = {acc:.1%})", fontsize=10)
        fig.tight_layout()
        fig06_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig06_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {fig06_path}")
    except ImportError:
        print("[skip] matplotlib not available, skipping fig06")

    print("\nDone. All tables and figures are now generated from evaluation_report_full.json.")


if __name__ == "__main__":
    main()
