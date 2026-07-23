# OESC-RAG

OESC-RAG is a research implementation of evidence-state-aware control for
retrieval-augmented generation. It separates evidence diagnosis from the
action taken by the system and supports rule-based, learned, and credal
controllers.

## States and actions

| Evidence state | Information action |
| --- | --- |
| sufficient | `answer` |
| missing | `retrieve-more` |
| conflicting | `report-conflict` |
| unanswerable | `abstain` |
| underspecified | `ask-clarification` |
| outdated | `retrieve-fresh` |

The credal controller retains multiple diagnostic views as state
distributions. It exposes lower and upper state probabilities, credal-set
diameter, center shift, and round-to-round contraction diagnostics.

## Repository layout

```text
oesc_rag/     Core library
configs/      Provider-neutral example configurations
scripts/      Data preparation, execution, and evaluation entry points
tests/        Offline unit tests
```

Benchmarks, model artifacts, prediction logs, caches, manuscripts, and local
notes are intentionally excluded from version control.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Configuration

Use an endpoint implementing the chat-completions interface. Credentials must
be supplied through the process environment and must not be written into a
YAML file:

```bash
export OPENAI_API_KEY="<secret>"
export OPENAI_BASE_URL="https://example.invalid/v1"
```

The committed YAML files contain placeholder model and endpoint values only.
Create any provider-specific configuration under a filename matching
`configs/*private*.yaml`; those files are ignored by Git.

## Running locally

Build or provide a local benchmark, then run a controller:

```bash
python scripts/01_build_data.py \
  --config configs/full.yaml \
  --out data/benchmark/samples.json

python scripts/02_run_pipeline.py \
  --config configs/full.yaml \
  --benchmark data/benchmark/samples.json \
  --controller credal \
  --out data/results/predictions.json
```

Generated files remain local. To verify the package without network access or
credentials, run:

```bash
python scripts/smoke_test.py
python -m unittest discover -s tests -v
```

## Paper-review artifacts

The `artifacts/` directory contains the question identifiers, fixed
round-aligned traces, and compact reports used for the paper's primary audits.
These files contain no API credentials. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the exact mapping between
released artifacts, scripts, and reported tests.

## Security and privacy

- Never commit credentials, private endpoints, provider-specific routing
  files, raw data, generated results, manuscripts, or local caches.
- The client reads the API key only from the process environment.
- Review staged files with `git diff --cached` before every push.
- See [SECURITY.md](SECURITY.md) for reporting and credential-handling rules.
