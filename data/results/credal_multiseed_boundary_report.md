# Strict no-leakage credal multiseed

Each row aggregates held-out test metrics across independent stratified splits. Within each seed, model family and hyperparameters are selected only by train-CV.

| Dataset | Objective | Seeds | Family counts | ActionAcc | FAR | OAR | CSAR | Utility | Train-CV |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| esc | boundary | 6 | kernel:3, lda:2, logistic:1 | 0.560+/-0.032 | 0.152+/-0.049 | 0.067+/-0.041 | 0.064+/-0.045 | -0.355+/-0.023 | 0.666+/-0.050 |
| real | boundary | 6 | kernel:4, logistic:2 | 0.521+/-0.015 | 0.129+/-0.058 | 0.189+/-0.032 | 0.066+/-0.047 | -0.350+/-0.023 | 0.517+/-0.030 |
