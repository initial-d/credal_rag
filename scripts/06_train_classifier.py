"""Train the learned state classifier (LogisticRegression + XGBoost) with 5-fold CV.

Input: benchmark samples + pipeline results (to get feature vectors).
Output: trained model pickle + CV classification report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.controller.learned_classifier import train_with_cv  # noqa: E402
from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.types import STATE_LABELS, StateFeatures  # noqa: E402

import yaml  # noqa: E402


def _load_features_from_results(results_path: str, gold_map: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X, y) from pipeline results file where X = feature vectors, y = gold state indices."""
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    label_to_idx = {l: i for i, l in enumerate(STATE_LABELS)}
    rows_x = []
    rows_y = []
    for d in data:
        sid = d["sample_id"]
        if sid not in gold_map:
            continue
        feats = StateFeatures(**d["features"])
        gold_state = gold_map[sid].gold_state
        if gold_state not in label_to_idx:
            continue
        rows_x.append(feats.as_vector())
        rows_y.append(label_to_idx[gold_state])

    return np.array(rows_x), np.array(rows_y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    parser.add_argument(
        "--results",
        default="data/results/oesc_full_rule.json",
        help="Pipeline results file to extract feature vectors from",
    )
    parser.add_argument("--out-dir", default=None, help="Override models_dir from config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = load_benchmark(args.benchmark)
    gold_map = {s.id: s for s in samples}

    X, y = _load_features_from_results(args.results, gold_map)
    print(f"Loaded {len(X)} samples with {len(STATE_LABELS)} classes")
    for i, label in enumerate(STATE_LABELS):
        print(f"  {label}: {int(np.sum(y == i))}")

    if len(X) < 10:
        print("Not enough samples to train. Exiting.")
        return

    models_dir = Path(args.out_dir or cfg.get("learned_classifier", {}).get("models_dir", "data/models"))
    models_dir.mkdir(parents=True, exist_ok=True)

    cv_folds = cfg.get("learned_classifier", {}).get("cv_folds", 5)
    backends = cfg.get("learned_classifier", {}).get("backends", ["logistic"])
    random_state = cfg.get("learned_classifier", {}).get("random_state", 42)

    for backend in backends:
        print(f"\n{'='*60}")
        print(f"Training: {backend}  (CV folds={cv_folds})")
        print(f"{'='*60}")
        try:
            result = train_with_cv(
                X=X,
                y=y,
                label_names=list(STATE_LABELS),
                backend=backend,
                cv_folds=cv_folds,
                random_state=random_state,
            )
        except Exception as e:
            print(f"[error] {backend}: {e}")
            continue

        # Save model
        model_path = models_dir / f"state_classifier_{backend}.pkl"
        result["model"].save(str(model_path))
        print(f"Saved model -> {model_path}")

        # Print results
        print(f"\nPer-fold accuracy: {[f'{a:.3f}' for a in result['per_fold_acc']]}")
        print(f"Mean CV accuracy:  {result['mean_acc']:.3f}")

        print("\nClassification report (CV predictions):")
        report = result["report"]
        header = f"{'class':<16} {'prec':>6} {'rec':>6} {'f1':>6} {'n':>5}"
        print(header)
        print("-" * len(header))
        for label in STATE_LABELS:
            if label in report:
                m = report[label]
                print(
                    f"{label:<16} {m['precision']:>6.2f} {m['recall']:>6.2f} "
                    f"{m['f1-score']:>6.2f} {int(m['support']):>5}"
                )

        # Save report as JSON
        report_path = models_dir / f"cv_report_{backend}.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "backend": backend,
                    "cv_folds": cv_folds,
                    "n_samples": len(X),
                    "mean_accuracy": result["mean_acc"],
                    "per_fold_acc": result["per_fold_acc"],
                    "report": report,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Saved CV report -> {report_path}")


if __name__ == "__main__":
    main()
