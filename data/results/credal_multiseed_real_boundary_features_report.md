# Strict no-leakage credal multiseed

Each row aggregates held-out test metrics across independent stratified splits. Within each seed, model family and hyperparameters are selected only by train-CV.

| Dataset | Objective | Seeds | Family counts | ActionAcc | FAR | OAR | CSAR | Utility | Train-CV |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| real-boundary | accuracy | 6 | kernel:1, logistic:5 | 0.700+/-0.014 | 0.116+/-0.039 | 0.196+/-0.033 | 0.083+/-0.037 | -0.322+/-0.017 | 0.703+/-0.023 |
