# Run report: titanic (leak-injection demo)

Backend: `offline-rules` / `rules-v1` · LLM calls: 13 · seed 42 · scikit-learn 1.9.1 · runtime 47.7 s

## Summary

The selected logistic_regression reached hold-out roc_auc 0.871.

## Table 1. Task contract (Planner)

| item | value |
|---|---|
| primary metric (fixed before modeling) | roc_auc |
| secondary metrics | accuracy, balanced_accuracy, f1, roc_auc, average_precision, brier |
| split | one-time stratified 80/20 split; test split locked until critic verdict = go |
| CV | StratifiedKFold(5, shuffle=True); inner 3-fold GridSearch for tuning |
| excluded a priori | PassengerId, Name, Ticket |

## Table 2. Column handling (Profiler, enforced by guards)

| column | action |
|---|---|
| PassengerId | drop |
| Pclass | numeric |
| Name | drop |
| Sex | categorical |
| Age | numeric |
| SibSp | numeric |
| Parch | numeric |
| Ticket | drop |
| Fare | numeric |
| Cabin | drop |
| Embarked | categorical |
| leak_score | drop |

## EDA findings (training split only)

- leak_score correlates with the target (r=+0.97) — *point-biserial r on train*
- Pclass correlates with the target (r=-0.35) — *point-biserial r on train*
- Fare correlates with the target (r=+0.28) — *point-biserial r on train*
- positive rate varies across Sex levels (spread 0.56) — *target rate by level*
- positive rate varies across Embarked levels (spread 0.67) — *target rate by level*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| title | title_from_text | Name | categorical | honorific encodes sex/age/status |
| family_size | sum_cols | ['SibSp', 'Parch'] | numeric | travelling group size |
| cabin_missing | missing_flag | Cabin | numeric | cabin recorded mostly for upper classes |

## Table 4. Nested cross-validation on the training split (mean ± std, 6 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 | 0.383 ± 0.003 |
| dummy_stratified | 0.531 ± 0.039 | 0.498 ± 0.042 | 0.367 ± 0.054 | 0.498 ± 0.042 | 0.385 ± 0.022 | 0.469 ± 0.039 |
| logistic_regression **(selected)** | 0.820 ± 0.035 | 0.809 ± 0.034 | 0.765 ± 0.042 | 0.872 ± 0.018 | 0.848 ± 0.027 | 0.132 ± 0.010 |
| random_forest | 0.817 ± 0.019 | 0.792 ± 0.019 | 0.742 ± 0.027 | 0.881 ± 0.026 | 0.865 ± 0.031 | 0.125 ± 0.011 |
| hist_gradient_boosting | 0.824 ± 0.029 | 0.809 ± 0.023 | 0.765 ± 0.030 | 0.885 ± 0.020 | 0.863 ± 0.025 | 0.123 ± 0.015 |
| svc_rbf | 0.827 ± 0.012 | 0.808 ± 0.013 | 0.763 ± 0.017 | 0.868 ± 0.029 | 0.844 ± 0.031 | 0.132 ± 0.012 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__C': 1.0}`

## Table 5. Critic probes (final round 1) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'title': 0.8, 'Sex': 0.77, 'Pclass': 0.685, 'Fare': 0.678, 'family_size': 0.655} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.539 (chance ≈ 0.5) |
| beats_baseline | hard | pass | roc_auc gain over dummy_stratified = +0.374 |
| cv_stability | soft | pass | roc_auc std = 0.018 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.000 |

Critic notes: Verdict follows the probe table in SKILL.md.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.838 | 0.828 | 0.788 | 0.871 | 0.828 | 0.131 |
| dummy_stratified | 0.520 | 0.485 | 0.348 | 0.485 | 0.379 | 0.480 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[96, 14], [15, 54]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

CV estimate 0.872 ± 0.018; hold-out 0.871.

## Key drivers

- leak_score correlates with the target (r=+0.97)
- Pclass correlates with the target (r=-0.35)
- Fare correlates with the target (r=+0.28)

## Limitations

- Small or historical dataset
- Sensitive attributes present; fairness not audited
- Default 0.5 threshold

## Next steps

- Calibrate probabilities
- Fairness audit by subgroup

## Orchestrator log

```
[   0.0s] setup             DEMO: injected leak_score = 0.8*y + noise
[   0.0s] split             stratified 80/20 split, seed 42: train 712, test 179 (locked)
[   0.0s] planner           primary metric = roc_auc; excluded ['PassengerId', 'Name', 'Ticket']
[   0.0s] profiler          keep numeric ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'leak_score'], categorical ['Sex', 'Embarked']
[   0.3s] eda               5 findings; leakage suspects ['leak_score']
[   0.3s] feature_engineer  features ['title', 'family_size', 'cabin_missing']
[   0.3s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting', 'svc_rbf']; running nested CV ...
[  22.2s] modeler           selected logistic_regression
[  22.8s] critic            round 0: verdict = FIX-FIRST; hard failures ['identifier_scan', 'single_feature_auc']
[  22.8s] orchestrator      revision 1: blocking ['leak_score'] and re-running stages 2-6
[  22.8s] guard             leak_score is excluded/blocked -> drop
[  22.8s] profiler          keep numeric ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'], categorical ['Sex', 'Embarked']
[  22.8s] feature_engineer  features ['title', 'family_size', 'cabin_missing']
[  22.8s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting', 'svc_rbf']; running nested CV ...
[  46.8s] modeler           selected logistic_regression
[  47.6s] critic            round 1: verdict = GO; hard failures []
[  47.6s] vault             test split released (1st and only access)
[  47.7s] holdout           logistic_regression: roc_auc = 0.8714
```
