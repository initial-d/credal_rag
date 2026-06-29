"""Artifact probe: can a classifier recover gold_state from question SURFACE form?

A synthetic-perturbation benchmark is open to the charge that the labels leak
through construction artifacts (LLM-rewrite style, length, punctuation) rather
than genuine evidence states. This probe trains a classifier on question-surface
features ONLY -- no evidence, no semantic state features -- and 5-fold CVs it
against the gold state. If it lands near the majority-class baseline and far
below the evidence-grounded OESC classifier (0.564), the benchmark's signal is
in the evidence, not in question-side artifacts.

Note: by construction, five of six states (sufficient/missing/unanswerable/
conflicting/outdated) reuse the *same* HotpotQA question; only underspecified
rewrites it. A question-only probe therefore cannot separate the evidence-side
states -- which is exactly the validity argument.

Zero API cost. Output: data/results/artifact_probe.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402

WH = ("what", "which", "who", "whom", "when", "where", "why", "how")
SUPERLATIVE = ("best", "most", "worst", "least", "top", "better", "ideal", "recommend")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def style_features(q: str) -> list[float]:
    """Pure stylistic features -- should carry no legitimate state signal."""
    toks = q.split()
    nch = len(q)
    return [
        nch,
        len(toks),
        (sum(len(t) for t in toks) / len(toks)) if toks else 0.0,
        q.count("?"),
        q.count(","),
        q.count('"') + q.count("'"),
        sum(c.isdigit() for c in q),
        (sum(c.isupper() for c in q) / nch) if nch else 0.0,
    ]


def lexical_features(q: str) -> list[float]:
    """Lexical cues that *may* legitimately mark a state (year->outdated,
    'or'/superlative->underspecified). Reported separately so the strict
    artifact test (style-only) stays clean."""
    ql = q.lower()
    return [
        float(bool(YEAR_RE.search(q))),
        float(" or " in ql),
        float(any(w in ql.split() for w in SUPERLATIVE)),
        float(sum(ql.split().count(w) for w in WH)),
    ]


def cv_eval(X, y, clf, classes) -> dict:
    pred = cross_val_predict(clf, X, y, cv=5)
    acc = accuracy_score(y, pred)
    macro_f1 = f1_score(y, pred, average="macro")
    per = {}
    for c in classes:
        mask = y == c
        per[c] = {
            "recall": float((pred[mask] == c).mean()) if mask.any() else 0.0,
            "support": int(mask.sum()),
        }
    return {"cv_accuracy": float(acc), "macro_f1": float(macro_f1), "per_state_recall": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--out", default="data/results/artifact_probe.json")
    args = ap.parse_args()

    samples = load_benchmark(args.benchmark)
    y = np.array([s.gold_state for s in samples])
    classes = sorted(set(y))
    X_style = np.array([style_features(s.question) for s in samples])
    X_all = np.array([style_features(s.question) + lexical_features(s.question)
                      for s in samples])

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    rf = RandomForestClassifier(n_estimators=300, random_state=0)
    majority = DummyClassifier(strategy="most_frequent")

    report = {
        "benchmark": args.benchmark,
        "n": len(samples),
        "majority_baseline_acc": float(cv_eval(X_style, y, majority, classes)["cv_accuracy"]),
        "uniform_chance": 1.0 / len(classes),
        "style_only": {
            "logreg": cv_eval(X_style, y, lr, classes),
            "rf": cv_eval(X_style, y, rf, classes),
        },
        "style_plus_lexical": {
            "logreg": cv_eval(X_all, y, lr, classes),
            "rf": cv_eval(X_all, y, rf, classes),
        },
        "reference_oesc_learned_cv": 0.564,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"n={report['n']}  majority={report['majority_baseline_acc']:.3f}  "
          f"chance={report['uniform_chance']:.3f}  OESC-feature ref=0.564")
    print(f"style-only   logreg={report['style_only']['logreg']['cv_accuracy']:.3f}  "
          f"rf={report['style_only']['rf']['cv_accuracy']:.3f}")
    print(f"style+lexical logreg={report['style_plus_lexical']['logreg']['cv_accuracy']:.3f}  "
          f"rf={report['style_plus_lexical']['rf']['cv_accuracy']:.3f}")
    print("\nstyle+lexical RF per-state recall (where any leakage shows up):")
    for c, m in report["style_plus_lexical"]["rf"]["per_state_recall"].items():
        print(f"  {c:16s} recall={m['recall']:.2f} (n={m['support']})")
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
