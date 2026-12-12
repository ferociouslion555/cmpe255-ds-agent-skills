# Run report: adult

Backend: `offline-rules` / `rules-v1` · LLM calls: 8 · seed 42 · scikit-learn 1.9.1 · runtime 239.8 s

## Summary

The selected hist_gradient_boosting reached hold-out roc_auc 0.930.

## Table 1. Task contract (Planner)

| item | value |
|---|---|
| primary metric (fixed before modeling) | roc_auc |
| secondary metrics | accuracy, balanced_accuracy, f1, roc_auc, average_precision, brier |
| split | one-time stratified 80/20 split; test split locked until critic verdict = go |
| CV | StratifiedKFold(5, shuffle=True); inner 3-fold GridSearch for tuning |
| excluded a priori | none |

## Table 2. Column handling (Profiler, enforced by guards)

| column | action |
|---|---|
| age | numeric |
| workclass | categorical |
| fnlwgt | numeric |
| education | categorical |
| education-num | numeric |
| marital-status | categorical |
| occupation | categorical |
| relationship | categorical |
| race | categorical |
| sex | categorical |
| capital-gain | numeric |
| capital-loss | numeric |
| hours-per-week | numeric |
| native-country | categorical |

## EDA findings (training split only)

- education-num correlates with the target (r=+0.34) — *point-biserial r on train*
- hours-per-week correlates with the target (r=+0.23) — *point-biserial r on train*
- age correlates with the target (r=+0.23) — *point-biserial r on train*
- positive rate varies across workclass levels (spread 0.45) — *target rate by level*
- positive rate varies across education levels (spread 0.50) — *target rate by level*
- positive rate varies across marital-status levels (spread 0.40) — *target rate by level*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| capital_net | diff_cols | ['capital-gain', 'capital-loss'] | numeric | net capital income |
| log_capital_gain | log1p | capital-gain | numeric | heavy right tail |

## Table 4. Nested cross-validation on the training split (mean ± std, 5 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.761 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.239 ± 0.000 | 0.239 ± 0.000 |
| dummy_stratified | 0.637 ± 0.002 | 0.498 ± 0.003 | 0.234 ± 0.004 | 0.498 ± 0.003 | 0.239 ± 0.001 | 0.363 ± 0.002 |
| logistic_regression | 0.854 ± 0.003 | 0.766 ± 0.004 | 0.662 ± 0.007 | 0.908 ± 0.001 | 0.773 ± 0.004 | 0.101 ± 0.001 |
| random_forest | 0.863 ± 0.002 | 0.767 ± 0.006 | 0.671 ± 0.008 | 0.918 ± 0.002 | 0.808 ± 0.004 | 0.094 ± 0.001 |
| hist_gradient_boosting **(selected)** | 0.871 ± 0.002 | 0.797 ± 0.004 | 0.708 ± 0.005 | 0.927 ± 0.001 | 0.826 ± 0.003 | 0.089 ± 0.001 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__learning_rate': 0.1, 'model__max_depth': None}`

## Table 5. Critic probes (final round 0) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'relationship': 0.779, 'marital-status': 0.769, 'education': 0.718, 'occupation': 0.713, 'education-num': 0.711} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.500 (chance ≈ 0.5) |
| beats_baseline | hard | pass | roc_auc gain over dummy_stratified = +0.429 |
| cv_stability | soft | pass | roc_auc std = 0.001 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.019 |

Critic notes: Verdict follows the probe table in SKILL.md.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.877 | 0.806 | 0.722 | 0.930 | 0.834 | 0.087 |
| logistic_regression | 0.855 | 0.767 | 0.663 | 0.908 | 0.772 | 0.101 |
| dummy_stratified | 0.641 | 0.501 | 0.237 | 0.501 | 0.240 | 0.359 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[7003, 428], [774, 1564]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

CV estimate 0.927 ± 0.001; hold-out 0.930.

## Key drivers

- education-num correlates with the target (r=+0.34)
- hours-per-week correlates with the target (r=+0.23)
- age correlates with the target (r=+0.23)

## Limitations

- Small or historical dataset
- Sensitive attributes present; fairness not audited
- Default 0.5 threshold

## Next steps

- Calibrate probabilities
- Fairness audit by subgroup

## Orchestrator log

```
[   0.2s] split             stratified 80/20 split, seed 42: train 39073, test 9769 (locked)
[   0.2s] planner           primary metric = roc_auc; excluded []
[   0.3s] profiler          keep numeric ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week'], categorical ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex', 'native-country']
[   0.7s] eda               6 findings; leakage suspects []
[   0.7s] feature_engineer  features ['capital_net', 'log_capital_gain']
[   0.7s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting']; running nested CV ...
[ 203.0s] modeler           selected hist_gradient_boosting
[ 234.5s] critic            round 0: verdict = GO; hard failures []
[ 234.5s] vault             test split released (1st and only access)
[ 239.8s] holdout           hist_gradient_boosting: roc_auc = 0.9302
```
