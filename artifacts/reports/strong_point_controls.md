# Strong point-only controls

The point family and hyperparameters are selected only inside each outer training fold.

| Backbone | Form | Point ActionAcc | Credal ActionAcc | Delta mean | Positive / significant seeds | Point AUC | Credal AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-v3.2 | static | 0.498 | 0.540 | +0.042 | 5/5 / 2/5 | 0.705 | 0.717 |
| DeepSeek-v3.2 | dynamic | 0.555 | 0.613 | +0.058 | 5/5 / 4/5 | 0.691 | 0.828 |
| DeepSeek-v3 | static | 0.554 | 0.573 | +0.020 | 4/5 / 0/5 | 0.660 | 0.688 |
| DeepSeek-v3 | dynamic | 0.582 | 0.614 | +0.031 | 5/5 / 1/5 | 0.747 | 0.805 |

Selected point families across outer folds: fullquad_logit=80, uncertainty_logit=23, rbf_svm=16, small_mlp=1
