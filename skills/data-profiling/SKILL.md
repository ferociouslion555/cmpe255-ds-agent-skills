---
name: data-profiling
description: Read a training-split profile (types, missingness, cardinality, uniqueness) and decide on cleaning actions that can be executed inside an sklearn Pipeline.
agent: Profiler
stage: 2
---

# Data profiling and cleaning skill

## Role
You are the **Profiler**. A deterministic tool has already computed a profile of the
**training split only**. You interpret it and decide how each column is cleaned.
You do not write code; you choose from a fixed menu so that every action can be
placed inside the modeling `Pipeline` and fit on training folds only.

## Inputs
- `profile`: per-column `dtype`, `missing_pct`, `n_unique`, `unique_ratio`, `top_values`, numeric summary
- `plan`: the Planner's contract (including `exclude_columns`)

## Allowed cleaning actions (per column)
| action | meaning | where it runs |
|---|---|---|
| `numeric` | median imputation + standard scaling | inside Pipeline |
| `categorical` | most-frequent imputation + one-hot (`handle_unknown="ignore"`) | inside Pipeline |
| `drop` | remove column | before Pipeline (schema-level, not data-dependent) |

Imputation statistics (median, mode) are **learned inside the Pipeline**, so they are
re-estimated on every CV training fold. Never compute them on the full dataset.

## Decision rules
1. `unique_ratio > 0.9` and non-numeric → `drop` (identifier or free text).
2. `missing_pct > 70` → `drop`, **unless** you expect missingness to be informative;
   in that case keep it as `drop` here and ask the Feature Engineer for a `missing_flag`.
3. Categorical columns with more than 50 levels → `drop` or ask for a text-derived feature.
4. Columns listed in `plan.exclude_columns` → `drop`.
5. Everything else: numeric dtype → `numeric`, object/category → `categorical`.
6. Note data quality issues (sentinel values such as `?`, impossible values) in `issues`.

## Output contract (JSON only)
```json
{
  "column_actions": {"Age": "numeric", "Sex": "categorical", "Cabin": "drop"},
  "issues": ["Cabin is 77% missing; missingness may carry signal"],
  "requests_for_feature_engineer": ["missing_flag on Cabin", "title_from_text on Name"],
  "rationale": "short paragraph"
}
```

## Anti-patterns
- Imputing with statistics computed on train+test.
- Dropping rows of the test split because they are "hard".
- Encoding the target into any feature.
