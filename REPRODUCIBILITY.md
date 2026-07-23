# Reproducibility guide

This repository releases the implementation, prompts, benchmark identifiers,
fixed round-aligned traces, and compact result reports used in the manuscript.
Raw upstream datasets and provider caches are not redistributed.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Released identifiers and traces

- `artifacts/benchmark/esc_bench_ids.json`: identifiers and operational labels
  for the 240-example controlled benchmark.
- `artifacts/benchmark/oesc_real_ids.json`: identifiers, source IDs, and labels
  for the 878-example public-source composite.
- `artifacts/traces/deepseek32_esc_minilm.json`: fixed V3.2 round-aligned trace.
- `artifacts/traces/deepseek3_esc_minilm.json`: fixed V3 round-aligned trace.

The two trace files can be copied to `data/results/round_aligned/` under their
existing filenames before rerunning the zero-API primary audits.

## Primary fixed-learner pooling audit

```bash
mkdir -p data/results/round_aligned
cp artifacts/traces/deepseek32_esc_minilm.json data/results/round_aligned/
cp artifacts/traces/deepseek3_esc_minilm.json data/results/round_aligned/
python scripts/45_pooling_semantics_audit.py
```

Reference output:

- `artifacts/reports/pooling_semantics_audit.json`
- `artifacts/reports/pooling_semantics_audit.md`

## Capacity-robust point controls and round alignment

```bash
python scripts/43_strong_point_controls.py
python scripts/42_round_alignment_audit.py
```

Reference outputs are the correspondingly named files under
`artifacts/reports/`.

## Hull-semantics stress tests

The released compact reports are:

- `artifacts/reports/credal_semantics_stress.json`
- `artifacts/reports/credal_semantics_crossmodel_stress.json`
- `artifacts/reports/credal_semantics_real_stress.json`

Scripts `37_collect_independent_expert_posteriors.py`,
`38_evaluate_independent_expert_posteriors.py`, and
`44_credal_semantics_stress_test.py` implement collection, evaluation, and the
predefined hull-preserving transformations. New collection requires a
provider-compatible API endpoint; evaluation of existing traces is offline.

## Secondary and boundary reports

Compact machine-readable reports for answer gating, geometry ablation,
bootstrap intervals, source correlation, and cost sensitivity are under
`artifacts/reports/`. The corresponding scripts are numbered `31`--`36`.

All data splits are grouped by original question. Repeated seeds are
robustness checks on the same questions, not independent datasets.
