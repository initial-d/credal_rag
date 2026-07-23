# Pooling-semantics audit

All representations use the same fixed balanced logistic classifier (C=1). Learned global pooling weights are fitted only on each outer training fold; outer folds are grouped by question.

| Backbone | Representation | Dim | ActionAcc | Macro-F1 | Answer AUC |
|---|---|---:|---:|---:|---:|
| DeepSeek-V3.2 | uniform_linear | 6 | 0.409 | 0.341 | 0.658 |
| DeepSeek-V3.2 | learned_linear | 6 | 0.393 | 0.319 | 0.648 |
| DeepSeek-V3.2 | uniform_log | 6 | 0.415 | 0.365 | 0.639 |
| DeepSeek-V3.2 | learned_log | 6 | 0.448 | 0.379 | 0.660 |
| DeepSeek-V3.2 | selected_restricted_linear | 13 | 0.485 | 0.481 | 0.667 |
| DeepSeek-V3.2 | credal_current | 19 | 0.496 | 0.490 | 0.688 |
| DeepSeek-V3.2 | credal_hull | 13 | 0.488 | 0.484 | 0.667 |
| DeepSeek-V3.2 | generator_list | 36 | 0.429 | 0.395 | 0.667 |
| DeepSeek-V3.2 | hull_vertices | 56 | 0.376 | 0.347 | 0.612 |
| DeepSeek-V3 | uniform_linear | 6 | 0.465 | 0.410 | 0.665 |
| DeepSeek-V3 | learned_linear | 6 | 0.428 | 0.379 | 0.611 |
| DeepSeek-V3 | uniform_log | 6 | 0.457 | 0.424 | 0.660 |
| DeepSeek-V3 | learned_log | 6 | 0.457 | 0.410 | 0.703 |
| DeepSeek-V3 | selected_restricted_linear | 13 | 0.502 | 0.470 | 0.652 |
| DeepSeek-V3 | credal_current | 19 | 0.538 | 0.518 | 0.682 |
| DeepSeek-V3 | credal_hull | 13 | 0.508 | 0.477 | 0.646 |
| DeepSeek-V3 | generator_list | 36 | 0.496 | 0.443 | 0.713 |
| DeepSeek-V3 | hull_vertices | 56 | 0.496 | 0.465 | 0.699 |

## Credal deltas under grouped trajectory bootstrap

A delta is target minus baseline. `Positive / significant` counts split seeds with positive point estimates / 95% bootstrap intervals above zero.

| Backbone | Comparison | Mean ActionAcc delta | Positive / significant | Mean AUC delta |
|---|---|---:|---:|---:|
| DeepSeek-V3.2 | learned_linear -> credal_current | +0.103 | 5/5 / 5/5 | +0.040 |
| DeepSeek-V3.2 | learned_log -> credal_current | +0.049 | 5/5 / 3/5 | +0.028 |
| DeepSeek-V3.2 | learned_linear -> credal_hull | +0.095 | 5/5 / 5/5 | +0.019 |
| DeepSeek-V3.2 | learned_log -> credal_hull | +0.040 | 5/5 / 1/5 | +0.008 |
| DeepSeek-V3.2 | selected_restricted_linear -> credal_hull | +0.003 | 3/5 / 0/5 | +0.001 |
| DeepSeek-V3.2 | hull_vertices -> credal_current | +0.120 | 5/5 / 5/5 | +0.076 |
| DeepSeek-V3.2 | generator_list -> credal_current | +0.067 | 5/5 / 4/5 | +0.021 |
| DeepSeek-V3 | learned_linear -> credal_current | +0.110 | 5/5 / 5/5 | +0.070 |
| DeepSeek-V3 | learned_log -> credal_current | +0.082 | 5/5 / 5/5 | -0.021 |
| DeepSeek-V3 | learned_linear -> credal_hull | +0.079 | 5/5 / 4/5 | +0.034 |
| DeepSeek-V3 | learned_log -> credal_hull | +0.051 | 5/5 / 2/5 | -0.057 |
| DeepSeek-V3 | selected_restricted_linear -> credal_hull | +0.006 | 4/5 / 0/5 | -0.006 |
| DeepSeek-V3 | hull_vertices -> credal_current | +0.043 | 5/5 / 3/5 | -0.017 |
| DeepSeek-V3 | generator_list -> credal_current | +0.042 | 5/5 / 1/5 | -0.032 |

## Direct pooled-distribution diagnostics

These figures use the pooled distribution directly, before the common downstream classifier.

| Backbone | Pool | ActionAcc | Macro-F1 | Answer AUC | NLL |
|---|---|---:|---:|---:|---:|
| DeepSeek-V3.2 | uniform_linear | 0.251 | 0.120 | 0.655 | 2.208 |
| DeepSeek-V3.2 | learned_linear | 0.266 | 0.163 | 0.650 | 2.167 |
| DeepSeek-V3.2 | uniform_log | 0.254 | 0.128 | 0.648 | 2.395 |
| DeepSeek-V3.2 | learned_log | 0.255 | 0.130 | 0.648 | 2.262 |
| DeepSeek-V3 | uniform_linear | 0.222 | 0.106 | 0.619 | 2.283 |
| DeepSeek-V3 | learned_linear | 0.244 | 0.148 | 0.620 | 2.239 |
| DeepSeek-V3 | uniform_log | 0.240 | 0.145 | 0.632 | 2.493 |
| DeepSeek-V3 | learned_log | 0.238 | 0.131 | 0.615 | 2.352 |

## Learned global weights

- DeepSeek-V3.2 / linear: sufficiency=0.000, missingness=0.027, conflict=0.301, ambiguity=0.202, freshness=0.197, exhaustion=0.274
- DeepSeek-V3.2 / log: sufficiency=0.093, missingness=0.000, conflict=0.001, ambiguity=0.207, freshness=0.532, exhaustion=0.166
- DeepSeek-V3 / linear: sufficiency=0.000, missingness=0.039, conflict=0.304, ambiguity=0.259, freshness=0.076, exhaustion=0.322
- DeepSeek-V3 / log: sufficiency=0.130, missingness=0.000, conflict=0.000, ambiguity=0.253, freshness=0.432, exhaustion=0.185

## Train-selected restricted-set widths

- DeepSeek-V3.2: epsilon=0.75: 3, epsilon=1.0: 27
- DeepSeek-V3: epsilon=0.5: 4, epsilon=0.75: 11, epsilon=1.0: 15
