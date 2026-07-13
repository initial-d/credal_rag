# Strict no-leakage credal multiseed

Each row aggregates held-out test metrics across independent stratified splits. Within each seed, model family and hyperparameters are selected only by train-CV.

| Dataset | Objective | Seeds | Family counts | ActionAcc | FAR | OAR | CSAR | Utility | Train-CV |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| esc | accuracy | 6 | kernel:2, lda:2, logistic:2 | 0.564+/-0.025 | 0.132+/-0.045 | 0.075+/-0.042 | 0.057+/-0.039 | -0.345+/-0.036 | 0.617+/-0.033 |
| esc | balanced | 6 | kernel:2, lda:2, logistic:2 | 0.564+/-0.025 | 0.132+/-0.045 | 0.075+/-0.042 | 0.057+/-0.039 | -0.345+/-0.036 | 0.617+/-0.033 |
| esc | closure | 6 | kernel:2, lda:1, logistic:3 | 0.567+/-0.031 | 0.133+/-0.052 | 0.083+/-0.052 | 0.056+/-0.040 | -0.350+/-0.043 | 0.553+/-0.039 |
| esc | safety | 6 | kernel:1, lda:2, logistic:3 | 0.562+/-0.024 | 0.117+/-0.045 | 0.092+/-0.049 | 0.054+/-0.038 | -0.337+/-0.043 | 0.426+/-0.034 |
| real | accuracy | 6 | kernel:4, lda:1, logistic:1 | 0.529+/-0.020 | 0.173+/-0.108 | 0.184+/-0.020 | 0.099+/-0.108 | -0.359+/-0.019 | 0.543+/-0.014 |
| real | balanced | 6 | kernel:4, lda:1, logistic:1 | 0.529+/-0.020 | 0.173+/-0.108 | 0.184+/-0.020 | 0.099+/-0.108 | -0.359+/-0.019 | 0.554+/-0.014 |
| real | closure | 6 | kernel:5, lda:1 | 0.537+/-0.014 | 0.094+/-0.013 | 0.191+/-0.028 | 0.032+/-0.021 | -0.350+/-0.016 | 0.464+/-0.033 |
| real | safety | 6 | kernel:5, lda:1 | 0.534+/-0.018 | 0.104+/-0.032 | 0.191+/-0.022 | 0.036+/-0.037 | -0.355+/-0.018 | 0.347+/-0.026 |
