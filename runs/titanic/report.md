# Run report: titanic

Backend: `cohere` / `command-a-03-2025` · LLM calls: 8 · seed 42 · scikit-learn 1.9.1 · runtime 190.4 s

## Summary

We developed a binary classification model to predict survival on the Titanic dataset, using roc_auc as the primary metric chosen before modeling. The best-performing model, Hist Gradient Boosting, achieved a roc_auc of 0.8864 ± 0.0213 in cross-validation, significantly outperforming both dummy baselines. On the hold-out test set, the model's roc_auc was 0.8341, lower than the CV estimate but still substantially better than the baselines.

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

## EDA findings (training split only)

- Sex is strongly associated with survival (female rate 0.74 vs male 0.19). — *target_rate_by_category*
- Embarked port 'missing' has a perfect positive rate of 1.0, suggesting potential leakage. — *target_rate_by_category*
- Pclass has a strong negative correlation with the target (-0.348) and lower mean for positives (1.941 vs 2.538). — *point_biserial, numeric_by_class*
- Fare has a moderate positive correlation with the target (0.275) and higher mean for positives (48.598 vs 21.386). — *point_biserial, numeric_by_class*
- Age has a weak negative correlation with the target (-0.073) and slightly lower mean for positives (28.33 vs 30.814). — *point_biserial, numeric_by_class*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| family_size | sum_cols | ['SibSp', 'Parch'] | numeric | Larger families may have different survival dynamics, as seen in the EDA. |
| fare_class_diff | diff_cols | ['Fare', 'Pclass'] | numeric | Interaction between Fare and Pclass may capture additional variance in survival rates. |
| cabin_missing | missing_flag | Cabin | numeric | Missing Cabin information may indicate lower socioeconomic status, affecting survival. |
| title | title_from_text | Name | categorical | Titles in names may encode social status or gender, which are relevant to survival. |
| log_fare | log1p | Fare | numeric | Log transformation of Fare may help normalize its distribution and improve model performance. |

## Table 4. Nested cross-validation on the training split (mean ± std, 5 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 | 0.383 ± 0.003 |
| dummy_stratified | 0.531 ± 0.039 | 0.498 ± 0.042 | 0.367 ± 0.054 | 0.498 ± 0.042 | 0.385 ± 0.022 | 0.469 ± 0.039 |
| logistic_regression | 0.819 ± 0.030 | 0.806 ± 0.028 | 0.761 ± 0.035 | 0.875 ± 0.019 | 0.851 ± 0.026 | 0.132 ± 0.011 |
| random_forest | 0.825 ± 0.020 | 0.806 ± 0.016 | 0.761 ± 0.021 | 0.886 ± 0.020 | 0.866 ± 0.027 | 0.123 ± 0.011 |
| hist_gradient_boosting **(selected)** | 0.825 ± 0.026 | 0.809 ± 0.020 | 0.765 ± 0.025 | 0.886 ± 0.021 | 0.867 ± 0.022 | 0.122 ± 0.014 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__learning_rate': 0.05, 'model__max_depth': None}`

## Table 5. Critic probes (final round 0) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'title': 0.8, 'Sex': 0.77, 'Pclass': 0.685, 'Fare': 0.678, 'log_fare': 0.678} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.492 (chance ≈ 0.5) |
| beats_baseline | hard | pass | roc_auc gain over dummy_stratified = +0.389 |
| cv_stability | soft | pass | roc_auc std = 0.021 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.011 |

Critic notes: All probes passed. The model selection process appears robust, with no signs of leakage or overfitting. The system is ready to proceed to the hold-out test split.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.816 | 0.799 | 0.752 | 0.834 | 0.806 | 0.147 |
| logistic_regression | 0.838 | 0.828 | 0.788 | 0.868 | 0.838 | 0.131 |
| dummy_stratified | 0.520 | 0.485 | 0.348 | 0.485 | 0.379 | 0.480 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[96, 14], [19, 50]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

The hold-out roc_auc of 0.8341 is notably lower than the cross-validation estimate of 0.8864 ± 0.0213, indicating potential overfitting or dataset shift. Despite this discrepancy, the model still outperforms the dummy baselines by a wide margin, suggesting it captures meaningful patterns in the data.

## Key drivers

- Sex: Female passengers had a significantly higher survival rate (0.74 vs 0.19 for males).
- Pclass: Lower passenger class was strongly associated with higher survival rates.
- Fare: Higher fare amounts were moderately correlated with increased survival.

## Limitations

- The dataset is relatively small (891 samples), limiting model generalization and robustness.
- Potential data leakage was identified in the 'Embarked' feature, which may have inflated model performance.
- The model's performance varies across metrics, with balanced accuracy and F1 scores showing room for improvement, particularly for the minority class.
- Threshold selection for classification was not optimized, which could impact real-world deployment.

## Next steps

- Investigate the 'Embarked' feature for potential data leakage and re-evaluate model performance without it.
- Explore techniques to improve minority class performance, such as class weighting or resampling.
- Conduct a fairness analysis to ensure the model does not disproportionately disadvantage certain passenger groups (e.g., males or lower-class passengers).
- Optimize threshold selection for classification based on business requirements and cost-benefit analysis.

## Orchestrator log

```
[   0.1s] split             stratified 80/20 split, seed 42: train 712, test 179 (locked)
[   5.3s] planner           primary metric = roc_auc; excluded ['PassengerId', 'Name', 'Ticket']
[  12.5s] profiler          keep numeric ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare'], categorical ['Sex', 'Embarked']
[  19.6s] eda               5 findings; leakage suspects ['Embarked']
[  26.1s] feature_engineer  features ['family_size', 'fare_class_diff', 'cabin_missing', 'title', 'log_fare']
[ 139.5s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting']; running nested CV ...
[ 178.3s] modeler           selected hist_gradient_boosting
[ 181.7s] critic            round 0: verdict = GO; hard failures []
[ 181.7s] vault             test split released (1st and only access)
[ 182.0s] holdout           hist_gradient_boosting: roc_auc = 0.8341
```
