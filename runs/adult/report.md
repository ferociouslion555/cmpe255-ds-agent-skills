# Run report: adult

Backend: `cohere` / `command-a-03-2025` · LLM calls: 8 · seed 42 · scikit-learn 1.9.1 · runtime 197.4 s

## Summary

We developed a binary classification model to predict income exceeding $50K using the Adult Census dataset. The primary metric, average precision, was chosen before modeling to focus on the minority class. The best-performing model, Hist Gradient Boosting, achieved an average precision of 0.825 on the holdout set, outperforming both dummy baselines and cross-validation estimates. Key drivers include marital status, education level, occupation, age, and capital gains, which were strongly associated with income based on exploratory data analysis.

## Table 1. Task contract (Planner)

| item | value |
|---|---|
| primary metric (fixed before modeling) | average_precision |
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

- Marital status is strongly associated with income (Married-civ-spouse rate 0.445 vs Never-married 0.046). — *target_rate_by_category*
- Education level shows a strong correlation with income (Bachelors rate 0.414, Masters 0.55). — *target_rate_by_category*
- Occupation type is highly predictive of income (Exec-managerial rate 0.473, Other-service 0.041). — *target_rate_by_category*
- Age has a moderate positive correlation with income (mean age: negative class 36.88, positive class 44.24). — *numeric_by_class*
- Capital gains show a large difference between income classes (mean: negative class 144.18, positive class 3879.97). — *numeric_by_class*
- Education-num has a strong positive correlation with income (correlation 0.335). — *point_biserial*

![target_rate_by_category.png](figures/target_rate_by_category.png)

![numeric_by_class.png](figures/numeric_by_class.png)

## Table 3. Engineered features (all fit inside the Pipeline)

| feature | op | input | type | justification |
|---|---|---|---|---|
| occupation_missing | missing_flag | occupation | numeric | Missing occupation data might indicate underemployment or unemployment, which could be predictive of income. |
| net_capital | sum_cols | ['capital-gain', 'capital-loss'] | numeric | Net capital (gain minus loss) is a more direct indicator of financial health than gains or losses alone. |
| log_hours_per_week | log1p | hours-per-week | numeric | Log transformation can help normalize the right-skewed distribution of hours worked per week, improving model performance. |
| occupation_title | title_from_text | occupation | categorical | Extracting titles from occupation can capture high-level job categories that are predictive of income. |

## Table 4. Nested cross-validation on the training split (mean ± std, 5 models)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| dummy_most_frequent | 0.761 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.239 ± 0.000 | 0.239 ± 0.000 |
| dummy_stratified | 0.637 ± 0.002 | 0.498 ± 0.003 | 0.234 ± 0.004 | 0.498 ± 0.003 | 0.239 ± 0.001 | 0.363 ± 0.002 |
| logistic_regression | 0.848 ± 0.002 | 0.755 ± 0.003 | 0.645 ± 0.005 | 0.901 ± 0.002 | 0.756 ± 0.005 | 0.104 ± 0.001 |
| random_forest | 0.859 ± 0.003 | 0.759 ± 0.006 | 0.658 ± 0.009 | 0.914 ± 0.002 | 0.797 ± 0.005 | 0.097 ± 0.001 |
| hist_gradient_boosting **(selected)** | 0.867 ± 0.003 | 0.788 ± 0.005 | 0.695 ± 0.007 | 0.924 ± 0.001 | 0.818 ± 0.003 | 0.091 ± 0.001 |

Brier score: lower is better; all others: higher is better.

![cv](figures/cv_comparison.png)

Selected hyper-parameters (refit on full training split): `{'model__learning_rate': 0.1, 'model__max_depth': None}`

## Table 5. Critic probes (final round 0) → verdict **GO**

| probe | type | result | detail |
|---|---|---|---|
| test_vault_untouched | hard | pass | access log length 0 |
| pipeline_integrity | hard | pass | features -> ColumnTransformer -> model, fit per fold |
| identifier_scan | hard | pass | columns with unique_ratio>0.95: [] |
| single_feature_auc | hard | pass | top single-feature CV AUCs {'relationship': 0.779, 'marital-status': 0.769, 'education': 0.718, 'education-num': 0.711, 'age': 0.699} |
| shuffled_label | hard | pass | ROC-AUC on permuted labels = 0.498 (chance ≈ 0.5) |
| beats_baseline | hard | pass | average_precision gain over dummy_stratified = +0.579 |
| cv_stability | soft | pass | average_precision std = 0.003 |
| multi_metric | soft | pass | 6 metrics: ['accuracy', 'balanced_accuracy', 'f1', 'roc_auc', 'average_precision', 'brier'] |
| suspicious_gain | soft | pass | gain over logistic regression = +0.062 |

Critic notes: All probes passed. The model selection process appears robust, with no signs of leakage or overfitting. The system is ready to proceed to the next stage.

## Table 6. Hold-out test split (single evaluation, threshold 0.5)

| model | accuracy | balanced_accuracy | f1 | roc_auc | average_precision | brier |
|---|---|---|---|---|---|---|
| selected | 0.871 | 0.792 | 0.704 | 0.927 | 0.825 | 0.089 |
| logistic_regression | 0.845 | 0.750 | 0.637 | 0.901 | 0.752 | 0.105 |
| dummy_stratified | 0.641 | 0.501 | 0.237 | 0.501 | 0.240 | 0.359 |

Confusion matrix (selected) [[TN, FP], [FN, TP]]: `[[7008, 423], [839, 1499]]`

![roc](figures/holdout_roc.png)

## CV estimate vs hold-out

The holdout average precision of 0.825 for Hist Gradient Boosting is slightly higher than its cross-validation estimate of 0.818 ± 0.003, indicating consistent performance. However, the holdout score for Logistic Regression (0.753) is lower than its CV estimate (0.756 ± 0.005), suggesting potential overfitting or variability in that model.

## Key drivers

- marital-status: married individuals had a higher income rate (0.445) compared to never-married (0.046)
- education-num: strong positive correlation (0.335) with income
- net_capital: large difference in mean values between income classes (negative class: 144.18, positive class: 3879.97)
- occupation_title: exec-managerial roles had a high income rate (0.473) compared to other-service (0.041)

## Limitations

- The dataset contains sensitive features like race and sex, which may introduce bias if not carefully handled.
- Class imbalance (23.9% minority class) could affect model performance, despite using average precision as the primary metric.
- High cardinality in categorical features (e.g., native-country, occupation) may limit generalizability and require further feature engineering.
- The threshold choice for classification was not optimized, which could impact real-world performance.

## Next steps

- Conduct a fairness audit to assess model performance across sensitive subgroups.
- Explore threshold optimization to balance precision and recall for the minority class.
- Investigate feature importance and potential interactions to improve interpretability and robustness.

## Orchestrator log

```
[   0.2s] split             stratified 80/20 split, seed 42: train 39073, test 9769 (locked)
[   3.5s] planner           primary metric = average_precision; excluded []
[   7.6s] profiler          keep numeric ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week'], categorical ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex', 'native-country']
[  14.2s] eda               6 findings; leakage suspects []
[  18.9s] feature_engineer  features ['occupation_missing', 'net_capital', 'log_hours_per_week', 'occupation_title']
[  21.4s] modeler           candidates ['dummy_most_frequent', 'dummy_stratified', 'logistic_regression', 'random_forest', 'hist_gradient_boosting']; running nested CV ...
[ 160.7s] modeler           selected hist_gradient_boosting
[ 182.5s] critic            round 0: verdict = GO; hard failures []
[ 182.5s] vault             test split released (1st and only access)
[ 188.4s] holdout           hist_gradient_boosting: average_precision = 0.8246
```
