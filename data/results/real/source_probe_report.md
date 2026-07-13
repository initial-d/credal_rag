# OESC-Real shortcut/source probe

Probes use no OESC evidence-state features.  They test recoverability of the gold state from question form or source metadata alone.

| Probe | CV accuracy | Macro-F1 |
|---|---:|---:|
| majority | 0.171 | 0.049 |
| question_style | 0.499 | 0.475 |
| question_style_plus_lexical | 0.531 | 0.510 |
| question_tfidf | 0.534 | 0.530 |
| source_identity_only | 0.999 | 0.999 |
| construction_metadata | 0.998 | 0.998 |

Source-group counts:

- hotpotqa: 450
- ambigqa: 150
- conflictqa: 150
- freshqa: 128
