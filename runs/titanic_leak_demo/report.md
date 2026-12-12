# Run report: titanic (leak-injection demo)

Backend: `cohere` / `command-a-03-2025` · LLM calls: 8 · seed 42 · scikit-learn 1.9.1 · runtime 57.7 s

## Summary

We developed a binary classification model to predict survival on the Titanic dataset, using roc_auc as the primary metric, chosen before modeling. The best-performing model, historical gradient boosting, achieved a cross-validation roc_auc of 0.8748 ± 0.0196, outperforming both dummy baselines. On the holdout set, it scored 0.8244, which is lower than the CV estimate but still significantly better than the baselines.

## Table 1. Task contract (Planner)

| item | value |
|---|---|
| primary metric (fixed before modeling) | roc_auc |
| secondary metrics | accuracy, balanced_accuracy, f1, roc_auc, average_precision, brier |
| split | one-time stratified 80/20 split; test split locked until critic verdict = go |
| CV | StratifiedKFold(5, shuffle=True); inner 3-fold GridSearch for tuning |
| excluded a priori | PassengerId, Name, Ticket, aux_score |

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
| aux_score | drop |

## EDA findings (training split only)

- Sex is strongly associated with survival (female rate 0.74 vs male 0.19). — *target_rate_by_category*
- Embarked has varying survival rates across ports (S: 0.33, C: 0.56, Q: 0.44, missing: 1.0). — *target_rate_by_category*
- Pclass has a moderate negative correlation with survival (-0.35). — *point_biserial*
- Fare has a moderate positive correlation with survival (0.28). — *point_biserial*
- Age has a weak negative correlation with survival (-0.07). — *point_biserial*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| family_size | sum_cols | ['SibSp', 'Parch'] | numeric | Family size may influence survival chances, as larger families could have more resources or support. |
| log_fare | log1p | Fare | numeric | Log transformation can help normalize the Fare distribution and capture its moderate positive correlation with survival. |
| age_missing | missing_flag | Age | numeric | Missing age values might indicate a specific demographic or group with distinct survival characteristics. |

## Table 4. Nested cross-validation on the training split (mean ± std, 5 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 | 0.383 ± 0.003 |
| dummy_stratified | 0.531 ± 0.039 | 0.498 ± 0.042 | 0.367 ± 0.054 | 0.498 ± 0.042 | 0.385 ± 0.022 | 0.469 ± 0.039 |
| logistic_regression | 0.791 ± 0.018 | 0.772 ± 0.017 | 0.717 ± 0.022 | 0.857 ± 0.023 | 0.828 ± 0.027 | 0.143 ± 0.010 |
| random_forest | 0.810 ± 0.021 | 0.788 ± 0.017 | 0.737 ± 0.022 | 0.874 ± 0.022 | 0.848 ± 0.033 | 0.132 ± 0.009 |
| hist_gradient_boosting **(selected)** | 0.815 ± 0.037 | 0.790 ± 0.035 | 0.740 ± 0.047 | 0.875 ± 0.020 | 0.856 ± 0.025 | 0.127 ± 0.012 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__learning_rate': 0.1, 'model__max_depth': 3}`

## Table 5. Critic probes (final round 0) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'Sex': 0.77, 'Pclass': 0.685, 'Fare': 0.678, 'log_fare': 0.678, 'family_size': 0.655} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.515 (chance ≈ 0.5) |
| beats_baseline | hard | pass | roc_auc gain over dummy_stratified = +0.377 |
| cv_stability | soft | pass | roc_auc std = 0.020 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.018 |

Critic notes: All probes passed. The model demonstrates robust performance across various metrics and shows no signs of leakage or overfitting. Proceed with confidence.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.793 | 0.764 | 0.704 | 0.824 | 0.794 | 0.152 |
| logistic_regression | 0.816 | 0.791 | 0.740 | 0.844 | 0.795 | 0.147 |
| dummy_stratified | 0.520 | 0.485 | 0.348 | 0.485 | 0.379 | 0.480 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[98, 12], [25, 44]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

The holdout roc_auc of 0.8244 is notably lower than the cross-validation estimate of 0.8748 ± 0.0196, indicating potential overfitting or dataset shift. However, the model still outperforms the dummy baselines by a substantial margin, suggesting it captures meaningful patterns in the data.

## Key drivers

- Sex: Female passengers had a significantly higher survival rate (0.74) compared to males (0.19).
- Pclass: Higher passenger class was moderately negatively correlated with survival (-0.35).
- Fare: Log-transformed fare had a moderate positive correlation with survival (0.28).

## Limitations

- The dataset is relatively small, limiting the model's ability to generalize to unseen data.
- The data may contain biases related to historical factors, such as gender and class, which could affect fairness.
- Missing values in Age and Embarked were handled with imputation and flags, but these may not fully capture the underlying patterns.
- The choice of threshold for classification was not optimized, which could impact real-world performance.

## Next steps

- Collect more data to improve model generalization and robustness.
- Conduct a fairness analysis to ensure the model does not perpetuate historical biases.
- Explore alternative imputation strategies for missing values to better capture their impact on survival.
- Optimize the classification threshold based on the specific application's cost-benefit trade-offs.

## Orchestrator log

```
[   0.0s] setup             DEMO: injected aux_score = 0.8*y + noise
[   0.1s] split             stratified 80/20 split, seed 42: train 712, test 179 (locked)
[   6.2s] planner           primary metric = roc_auc; excluded ['PassengerId', 'Name', 'Ticket', 'aux_score']
[  11.1s] profiler          keep numeric ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'], categorical ['Sex', 'Embarked']
[  17.1s] eda               5 findings; leakage suspects ['Embarked']
[  22.0s] feature_engineer  features ['family_size', 'log_fare', 'age_missing']
[  24.1s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting']; running nested CV ...
[  45.8s] modeler           selected hist_gradient_boosting
[  48.5s] critic            round 0: verdict = GO; hard failures []
[  48.5s] vault             test split released (1st and only access)
[  48.8s] holdout           hist_gradient_boosting: roc_auc = 0.8244
```
