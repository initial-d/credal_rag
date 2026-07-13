# OESC-RAG

Evidence-state control for reliable retrieval-augmented generation.
Instead of the usual `retrieve -> generate` pipeline, the
system first estimates the **state of the retrieved evidence** for a
question and then chooses an *information action* rather than always
answering:

| Evidence state  | Action              |
| --------------- | ------------------- |
| sufficient      | `answer`            |
| missing         | `retrieve-more`     |
| conflicting     | `report-conflict`   |
| underspecified  | `ask-clarification` |
| budget-exhausted / unanswerable | `abstain` |
| outdated        | `retrieve-fresh`    |

A diagnostic layer extracts an 11-dimensional evidence-state signature
(coverage, answer support, critical-need recall, source conflict, answer /
claim disagreement, freshness, intent ambiguity, criterion ambiguity,
strict sufficiency, retrieval novelty); a controller (rule-based,
learned-logistic, or credal)
maps the signature to one of the six actions.  Credal calibration is an
optional risk-monitoring layer: it lifts diagnostic groups into a
finitely generated credal set over evidence states and uses diameter
expansion as an evidence-state shift alarm, while the primary empirical
object remains the structured evidence-state signature and its auditors.

---

## 1. Repository layout

```
oesc_rag/                  # core library
  llm.py                   # OpenAI-compatible chat client (retry + on-disk cache)
  orchestrator.py          # end-to-end OESC loop
  types.py                 # shared dataclasses, state/action enums
  data/                    # benchmark construction + dataset loaders
    build_benchmark.py     #   six-state perturbation builder
    load_hotpotqa.py       #   sufficient / missing / unanswerable source
    load_conflictqa.py     #   conflicting source
    load_ambigqa.py        #   underspecified source
    load_freshqa.py        #   outdated source
    inject_*.py            #   conflict / outdated / underspecified perturbations
  retrieval/               # BM25 retriever + multi-view query rewriter
  pipeline/                # per-stage modules (need decomposition, answer gen,
                           #   claim extraction/verification, intent, freshness,
                           #   volatility, cross-answer check, feature extractor)
  controller/              # rule_classifier, learned_classifier, credal_controller, action_mapper
  generation/              # conflict / clarification / abstention generators
  baselines/               # vanilla, self-consistency, verifier-only,
                           #   direct-LLM, verifier+heuristic, agentic (FLARE),
                           #   LLM-as-classifier, adaptive-RAG
  evaluation/              # metrics (ActionAcc, FAR, OAR, UCR, CSAR, Utility, ...)

configs/                   # YAML run configs (model routing, thresholds, budget)
scripts/                   # numbered, ordered reproduction scripts (see below)
data/
  benchmark/               # built benchmarks (synthetic 240 + real large-scale)
  results/                 # per-sample prediction logs + evaluation reports
  models/                  # locally generated calibrators + diagnostic reports
```

> Note: `data/cache/` and `data/raw/` are git-ignored (LLM cache and raw
> datasets — large and reproducible). The synthetic and real benchmarks plus
> all prediction logs are committed so results can be re-evaluated offline.

---

## 2. Setup

Requires Python >= 3.10.

```bash
pip install -e .          # or: pip install -r requirements.txt
```

The pipeline talks to any **OpenAI-compatible** chat-completions endpoint.
Credentials and endpoint are read from environment variables (never hard-coded):

```bash
export OPENAI_API_KEY="<your key>"
export OPENAI_BASE_URL="https://<your-openai-compatible-endpoint>/v1"
```

Each config under `configs/` selects which model backs each module (default
`default-chat-model`) and may set `api.base_url`; leave `api.api_key` unset so the key
is taken from `OPENAI_API_KEY`. `cross_*.yaml` swap the backbone for
robustness runs; `full_volatility*.yaml` enable the volatility-aware freshness
scorer.

---

## 3. Reproduction

All scripts are numbered in run order. Default paths assume the committed
benchmark; pass `--limit N` for a quick smoke run.

### 3.1 Synthetic six-state benchmark (240 samples)

```bash
# (optional) rebuild the benchmark from source datasets
python scripts/01_build_data.py --config configs/full.yaml \
    --out data/benchmark/samples_full.json

# run the OESC pipeline (rule or credal controller)
python scripts/02_run_pipeline.py --controller rule \
    --out data/results/oesc_full_rule.json
python scripts/02_run_pipeline.py --controller credal \
    --out data/results/oesc_full_credal.json

# run baselines
python scripts/03_run_baselines.py            # vanilla / self-consistency / verifier-only
python scripts/run_strong_baselines.py        # direct-LLM / verifier+heuristic / agentic / LLM-classifier / adaptive-RAG

# aggregate held-out test metrics into one report
python scripts/04_evaluate.py \
    --ids-file data/results/credal_memory_split.json \
    --ids-key test_ids \
    --out data/results/evaluation_report_full.json
```

### 3.2 Strict no-leakage credal calibrator

```bash
python scripts/25_train_credal_memory.py \
    --calibrator auto \
    --eval-split test \
    --split-report data/results/credal_memory_split.json \
    --memory-out data/models/credal_calibrator.pkl \
    --report data/results/credal_calibrator_report.json
```

The default `configs/full.yaml` uses `controller.type: credal` and loads
`data/models/credal_calibrator.pkl`. The calibrator first maps each logged
round to a credal geometry vector (center, lower/upper probabilities, diameter,
contraction ratio, and center shift), then selects a shrinkage/margin family by
train-only cross-validation. The written result files contain only held-out test
predictions by default.

### 3.3 Offline statistics (no API calls — recomputed from prediction logs)

```bash
python scripts/20_artifact_probe.py           # surface-feature probe (benchmark-validity check)
python scripts/18_bootstrap_ci.py \
    --ids-file data/results/credal_memory_split.json \
    --ids-key test_ids \
    --reference oesc-credal \
    --out data/results/bootstrap_ci_credal_testids.json
python scripts/26_multiseed_credal.py \
    --datasets esc real \
    --objectives accuracy balanced safety closure \
    --seeds 0 1 2 3 4 42 \
    --out data/results/credal_multiseed_report.json \
    --markdown-out data/results/credal_multiseed_report.md

# criterion-aware Real-source boundary auditors, still strict no-leakage
python scripts/29_backfill_boundary_auditors.py \
    --benchmark data/benchmark/oesc_real.json \
    --input data/results/real/oesc_full_rule.json \
    --output data/results/real/oesc_full_rule_boundary.json
python scripts/26_multiseed_credal.py \
    --datasets real-boundary \
    --objectives accuracy \
    --seeds 0 1 2 3 4 42 \
    --out data/results/credal_multiseed_real_boundary_features_report.json \
    --markdown-out data/results/credal_multiseed_real_boundary_features_report.md
```

### 3.4 Large-scale real benchmark (OESC-Real)

```bash
python scripts/21_build_oesc_real.py --per-state 150 \
    --out data/benchmark/oesc_real.json

python scripts/02_run_pipeline.py --controller rule \
    --benchmark data/benchmark/oesc_real.json \
    --out data/results/real/oesc_full_rule.json
python scripts/25_train_credal_memory.py \
    --benchmark data/benchmark/oesc_real.json \
    --source-results data/results/real/oesc_full_rule.json \
    --out-results data/results/real/oesc_full_credal.json \
    --memory-out data/models/real/credal_calibrator.pkl \
    --report data/results/real/credal_calibrator_report.json \
    --split-report data/results/real/credal_memory_split.json \
    --calibrator auto \
    --eval-split test
python scripts/03_run_baselines.py --benchmark data/benchmark/oesc_real.json \
    --out-dir data/results/real
python scripts/04_evaluate.py --benchmark data/benchmark/oesc_real.json \
    --results-dir data/results/real \
    --ids-file data/results/real/credal_memory_split.json \
    --ids-key test_ids \
    --out data/results/real/evaluation_report_real.json
python scripts/18_bootstrap_ci.py --benchmark data/benchmark/oesc_real.json \
    --results-dir data/results/real \
    --ids-file data/results/real/credal_memory_split.json \
    --ids-key test_ids \
    --reference oesc-credal \
    --out data/results/real/bootstrap_ci_credal_testids.json

python scripts/18_bootstrap_ci.py --benchmark data/benchmark/oesc_real.json \
    --results-dir data/results/real \
    --ids-file data/results/real/credal_boundary_features_split.json \
    --ids-key test_ids \
    --extra-method oesc-credal-boundary=oesc_full_credal_boundary_features.json \
    --reference oesc-credal-boundary \
    --out data/results/real/bootstrap_ci_credal_boundary_features_testids.json

python scripts/23_cross_backbone_ci.py        # cross-backbone robustness with CIs
```

### 3.5 Ablations, held-out, recovery

```bash
python scripts/05_run_ablations.py            # remove each feature group
python scripts/14_heldout_multiseed.py        # multi-seed held-out (e.g. outdated transfer)
python scripts/16_run_recovery.py             # iterative-loop recovery on missing-evidence pairs
```

---

## 4. Metrics

Defined in `oesc_rag/evaluation/metrics.py`, all computed from per-sample
prediction logs:

- **ActionAcc** — six-way information-action accuracy (headline metric)
- **FAR** — false-answer rate (answered when it should not)
- **OAR** — over-abstention rate (abstained when it should have answered)
- **UCR** — unsupported-claim rate
- **CSAR** — correct-and-supported answer rate
- **Utility** — cost-adjusted utility, `U = CSAR - alpha*FAR - beta*UCR - gamma*Cost - delta*OAR`

---

## 5. Notes

- Outputs in `data/results/*.json` are per-sample lists with the predicted
  state/action, the 11-d feature vector, candidate answers, verifications, and
  call cost — enough to recompute every reported number offline.
- Re-running with the on-disk LLM cache (`data/cache/llm/`) makes pipeline
  re-runs deterministic and cheap.
- No credentials are stored in the repo; configs point at a placeholder
  endpoint and read the key from `OPENAI_API_KEY`.
