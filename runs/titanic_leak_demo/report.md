# Run report: titanic (leak-injection demo)

Backend: `cohere` / `command-a-03-2025` · LLM calls: 8 · seed 42 · scikit-learn 1.9.1 · runtime 57.1 s

## Summary

We developed a binary classification model to predict survival on the Titanic dataset, using 'roc_auc' as the primary metric, chosen before modeling. The best-performing model, Hist Gradient Boosting, achieved a cross-validation ROC AUC of 0.8855 ± 0.0204, outperforming both dummy baselines. On the holdout test set, the model scored 0.8374, which is lower than the CV estimate.

## Table 1. Task contract (Planner)

| item | value |
|---|---|
| primary metric (fixed before modeling) | roc_auc |
| secondary metrics | accuracy, balanced_accuracy, f1, roc_auc, average_precision, brier |
| split | one-time stratified 80/20 split; test split locked until critic verdict = go |
| CV | StratifiedKFold(5, shuffle=True); inner 3-fold GridSearch for tuning |
| excluded a priori | PassengerId, Name, Ticket, leak_score |

## Table 2. Column handling (Profiler, enforced by guards)

| column | action |
|---|---|
| PassengerId | drop |
| Pclass | categorical |
| Name | drop |
| Sex | categorical |
| Age | numeric |
| SibSp | categorical |
| Parch | categorical |
| Ticket | drop |
| Fare | numeric |
| Cabin | drop |
| Embarked | categorical |
| leak_score | drop |

## EDA findings (training split only)

- Passenger class (Pclass) is strongly associated with survival, with first-class passengers having a survival rate of 0.649 compared to 0.243 for third-class passengers. — *target_rate_by_category.Pclass*
- Sex is strongly associated with survival, with females having a survival rate of 0.743 compared to 0.185 for males. — *target_rate_by_category.Sex*
- The number of siblings/spouses aboard (SibSp) shows a varying survival rate, with 0 siblings/spouses having a rate of 0.344 and 1 having 0.537, while higher counts (e.g., 8) have a rate of 0.0. — *target_rate_by_category.SibSp*
- The number of parents/children aboard (Parch) shows a varying survival rate, with 0 parents/children having a rate of 0.341 and 1 having 0.543, while higher counts (e.g., 6) have a rate of 0.0. — *target_rate_by_category.Parch*
- Embarked port shows differences in survival rates, with Southampton (S) at 0.328, Cherbourg (C) at 0.561, and Queenstown (Q) at 0.436. The 'missing' category has a survival rate of 1.0, which is a leakage suspect. — *target_rate_by_category.Embarked*
- Fare has a moderate positive correlation with survival (0.275) and a higher mean for survivors (48.598) compared to non-survivors (21.386). — *numeric_by_class.Fare, point_biserial.Fare*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| log_fare | log1p | Fare | numeric | log transformation can help reduce skewness and improve the relationship between Fare and survival |
| cabin_missing | missing_flag | Cabin | numeric | missing cabin information might indicate lower socioeconomic status, which could be related to survival |
| title | title_from_text | Name | categorical | titles may encode social status or gender, which could be correlated with survival |

## Table 4. Nested cross-validation on the training split (mean ± std, 5 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 | 0.383 ± 0.003 |
| dummy_stratified | 0.531 ± 0.039 | 0.498 ± 0.042 | 0.367 ± 0.054 | 0.498 ± 0.042 | 0.385 ± 0.022 | 0.469 ± 0.039 |
| logistic_regression | 0.816 ± 0.023 | 0.806 ± 0.021 | 0.761 ± 0.026 | 0.871 ± 0.018 | 0.847 ± 0.031 | 0.134 ± 0.010 |
| random_forest | 0.816 ± 0.022 | 0.791 ± 0.024 | 0.740 ± 0.032 | 0.879 ± 0.025 | 0.857 ± 0.034 | 0.127 ± 0.011 |
| hist_gradient_boosting **(selected)** | 0.827 ± 0.018 | 0.809 ± 0.013 | 0.765 ± 0.017 | 0.885 ± 0.020 | 0.859 ± 0.027 | 0.125 ± 0.012 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__learning_rate': 0.1, 'model__max_depth': 3}`

## Table 5. Critic probes (final round 0) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'title': 0.8, 'Sex': 0.77, 'Pclass': 0.685, 'Fare': 0.678, 'log_fare': 0.678} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.525 (chance ≈ 0.5) |
| beats_baseline | hard | pass | roc_auc gain over dummy_stratified = +0.388 |
| cv_stability | soft | pass | roc_auc std = 0.020 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.014 |

Critic notes: All probes passed. The model demonstrates robust performance with stable cross-validation results and a reasonable gain over the baseline. No issues detected.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.799 | 0.771 | 0.714 | 0.837 | 0.813 | 0.149 |
| logistic_regression | 0.810 | 0.794 | 0.746 | 0.855 | 0.811 | 0.137 |
| dummy_stratified | 0.520 | 0.485 | 0.348 | 0.485 | 0.379 | 0.480 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[98, 12], [24, 45]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

The holdout ROC AUC of 0.8374 is notably lower than the cross-validation estimate of 0.8855. This discrepancy may indicate overfitting or differences between the training and test distributions, highlighting the need for further investigation.

## Key drivers

- Pclass: first-class passengers had a higher survival rate
- Sex: females had a significantly higher survival rate
- Fare: higher fares were associated with increased survival
- SibSp and Parch: having fewer family members aboard was linked to higher survival

## Limitations

- The dataset is relatively small, limiting model generalization.
- Potential fairness concerns due to strong survival disparities by sex and passenger class.
- The 'missing' category in Embarked may indicate data leakage, despite exclusion.
- Threshold choice for classification was not optimized, which could impact real-world performance.

## Next steps

- Investigate the discrepancy between CV and holdout performance.
- Explore fairness implications of the model's predictions.
- Test the model on a larger, more diverse dataset to improve robustness.
- Optimize the classification threshold for specific use case requirements.

## Orchestrator log

```
[   0.0s] setup             DEMO: injected leak_score = 0.8*y + noise
[   0.1s] split             stratified 80/20 split, seed 42: train 712, test 179 (locked)
[   5.7s] planner           primary metric = roc_auc; excluded ['PassengerId', 'Name', 'Ticket', 'leak_score']
[  10.8s] profiler          keep numeric ['Age', 'Fare'], categorical ['Pclass', 'Sex', 'SibSp', 'Parch', 'Embarked']
[  18.6s] eda               6 findings; leakage suspects ['Embarked']
[  23.6s] guard             rejected feature {'op': 'sum_cols', 'columns': ['SibSp', 'Parch'], 'name': 'family_size', 'type': 'numeric', 'why': 'family size may influence survival chances, as larger families could have different evacuation strategies or priorities'} (numeric op on categorical column)
[  23.6s] feature_engineer  features ['log_fare', 'cabin_missing', 'title']
[  25.5s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting']; running nested CV ...
[  46.5s] modeler           selected hist_gradient_boosting
[  49.1s] critic            round 0: verdict = GO; hard failures []
[  49.1s] vault             test split released (1st and only access)
[  49.4s] holdout           hist_gradient_boosting: roc_auc = 0.8374
```
