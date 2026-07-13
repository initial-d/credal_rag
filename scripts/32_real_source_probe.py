"""Probe whether OESC-Real labels can be recovered from non-evidence shortcuts.

The probes are diagnostic rather than controller baselines.  They deliberately
avoid OESC evidence-state features and ask how much label information is
available from question surface form or dataset/source metadata alone.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402


WH = ("what", "which", "who", "whom", "when", "where", "why", "how")
SUPERLATIVE = ("best", "most", "worst", "least", "top", "better", "ideal", "recommend")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def style_features(q: str) -> list[float]:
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
    ql = q.lower()
    toks = ql.split()
    return [
        float(bool(YEAR_RE.search(q))),
        float(" or " in ql),
        float(any(w in toks for w in SUPERLATIVE)),
        float(sum(toks.count(w) for w in WH)),
    ]


def source_group(sample) -> str:
    sources = sorted({d.source for d in (sample.initial_evidence + sample.evidence_pool)})
    return "+".join(sources) or "unknown"


def source_dict(sample, include_construction: bool = False) -> dict[str, float | str]:
    init_sources = [d.source for d in sample.initial_evidence]
    pool_sources = [d.source for d in sample.evidence_pool]
    init_titles = [d.title for d in sample.initial_evidence]
    timestamps = [d.timestamp for d in sample.initial_evidence + sample.evidence_pool if d.timestamp]
    out: dict[str, float | str] = {
        "source_group": source_group(sample),
        **{f"init_source={s}": float(c) for s, c in Counter(init_sources).items()},
        **{f"pool_source={s}": float(c) for s, c in Counter(pool_sources).items()},
    }
    if include_construction:
        out.update({
        "n_initial": float(len(sample.initial_evidence)),
        "n_pool": float(len(sample.evidence_pool)),
        "n_supporting": float(len(sample.supporting_doc_ids)),
        "source_qid_prefix": re.split(r"[:/_-]", sample.source_qid or "none")[0],
        "id_nonstate_prefix": re.sub(r"^(suff|miss|conf|unan|unde|outd)[_-]?", "", sample.id).split("_")[0],
        "has_conflict_doc": float(sample.conflict_doc is not None),
        "has_fresh_doc": float(bool(sample.fresh_doc_ids)),
        "time_sensitive_flag": float(bool(sample.time_sensitive)),
        "has_latent_criteria": float(bool(sample.latent_criteria)),
        "has_original_question": float(bool(sample.original_question)),
        "has_timestamp": float(bool(timestamps)),
        "title_has_year": float(any(bool(YEAR_RE.search(t or "")) for t in init_titles)),
        })
    return out


def evaluate(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    per = {}
    for c in classes:
        mask = y == c
        per[c] = {
            "recall": float(np.mean(pred[mask] == c)) if np.any(mask) else 0.0,
            "support": int(np.sum(mask)),
        }
    return {
        "cv_accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "per_state_recall": per,
    }


def cv_predict(clf, X, y, seed: int) -> np.ndarray:
    counts = Counter(y.tolist())
    n_splits = max(2, min(5, min(counts.values())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(clf, X, y, cv=cv)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/oesc_real.json")
    ap.add_argument("--out", default="data/results/real/source_probe_report.json")
    ap.add_argument("--markdown-out", default="data/results/real/source_probe_report.md")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = load_benchmark(str(ROOT / args.benchmark))
    y = np.asarray([s.gold_state for s in samples])
    classes = sorted(set(y.tolist()))

    X_style = np.asarray([style_features(s.question) for s in samples], dtype=float)
    X_lex = np.asarray([style_features(s.question) + lexical_features(s.question) for s in samples], dtype=float)
    questions = np.asarray([s.question for s in samples])
    source_rows = [source_dict(s, include_construction=False) for s in samples]
    construction_rows = [source_dict(s, include_construction=True) for s in samples]

    majority = DummyClassifier(strategy="most_frequent")
    linear = lambda: LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", random_state=args.seed)
    style_clf = make_pipeline(StandardScaler(), linear())
    source_clf = make_pipeline(DictVectorizer(sparse=True), linear())
    tfidf_clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000), linear())

    report = {
        "benchmark": args.benchmark,
        "n": len(samples),
        "state_counts": dict(Counter(y.tolist())),
        "source_group_counts": dict(Counter(source_group(s) for s in samples)),
        "probes": {
            "majority": evaluate(y, cv_predict(majority, X_style, y, args.seed), classes),
            "question_style": evaluate(y, cv_predict(style_clf, X_style, y, args.seed), classes),
            "question_style_plus_lexical": evaluate(y, cv_predict(style_clf, X_lex, y, args.seed), classes),
            "question_tfidf": evaluate(y, cv_predict(tfidf_clf, questions, y, args.seed), classes),
            "source_identity_only": evaluate(y, cv_predict(source_clf, source_rows, y, args.seed), classes),
            "construction_metadata": evaluate(y, cv_predict(source_clf, construction_rows, y, args.seed), classes),
        },
        "interpretation": (
            "High source-metadata recovery means OESC-Real should be described as a composite "
            "public-dataset action-selection validation set, not as a deployment IID sample. "
            "Question-only recovery measures possible surface-form shortcuts; it is not an "
            "evidence controller baseline."
        ),
    }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# OESC-Real shortcut/source probe",
        "",
        "Probes use no OESC evidence-state features.  They test recoverability of the gold state from question form or source metadata alone.",
        "",
        "| Probe | CV accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    for name, block in report["probes"].items():
        lines.append(f"| {name} | {block['cv_accuracy']:.3f} | {block['macro_f1']:.3f} |")
    lines.extend(["", "Source-group counts:", ""])
    for fam, count in sorted(report["source_group_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"- {fam}: {count}")
    md = ROOT / args.markdown_out
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(md.read_text(encoding="utf-8"))
    print(f"JSON -> {out}")
    print(f"Markdown -> {md}")


if __name__ == "__main__":
    main()
