# Skill-Driven Multi-Agent Data Science with Leakage-Safe Evaluation

CMPE 255 Data Mining · Midterm assignment · Ameya Mathew (SJSU)

**Video walkthrough:** https://www.youtube.com/watch?v=Q67WRWfDJ74

This repository contains seven `SKILL.md` skills and a multi-agent system that applies
them end to end on two tabular classification datasets, **Titanic** and **Adult Income**.
Each agent is a Cohere chat model (`command-a-03-2025`) whose system prompt is its skill
file. The agents propose decisions in JSON; deterministic code checks each proposal before
it runs. The design goal is to prevent *reward hacking*: the system must not be able to make
its own score look better through leakage, metric shopping, or repeated use of the test set.

---

## 1. Architecture

```
            ┌──────────────── orchestrator (owns the TestVault) ────────────────┐
 raw data → │ stratified 80/20 split ──► test split LOCKED in TestVault          │
            │                                                                    │
            │ 1 Planner ─► 2 Profiler ─► 3 EDA ─► 4 Feature Eng. ─► 5 Modeler    │
            │     ▲            ▲                       ▲               │         │
            │     │            └──── fix-first ────────┴───────────────┤         │
            │     │                                                    ▼         │
            │     │                                     6 Critic (leakage audit) │
            │     │                                       │ go      │ stop       │
            │     │                       TestVault.release()      no score      │
            │     │                                       ▼                      │
            │     └───────────────────────────── 7 Reporter ─► report.md         │
            └────────────────────────────────────────────────────────────────────┘
```

| # | Agent | Skill | Decides | Checked by code |
|---|---|---|---|---|
| 1 | Planner | [`skills/planning`](skills/planning/SKILL.md) | primary metric, excluded columns | accuracy is not allowed as the primary metric; CV is fixed at StratifiedKFold(5) |
| 2 | Profiler | [`skills/data-profiling`](skills/data-profiling/SKILL.md) | numeric / categorical / drop per column | only menu actions; excluded and blocked columns are forced to `drop` |
| 3 | EDA Analyst | [`skills/eda`](skills/eda/SKILL.md) | findings, leakage suspects, feature ideas | statistics are computed on the training split only |
| 4 | Feature Engineer | [`skills/feature-engineering`](skills/feature-engineering/SKILL.md) | derived features | whitelist of 5 fold-safe ops; unknown columns, blocked columns and the target are rejected |
| 5 | Modeler | [`skills/modeling`](skills/modeling/SKILL.md) | candidate models, final selection | two dummy baselines and logistic regression are always added; the selection must be a non-dummy model that was evaluated |
| 6 | Critic | [`skills/leakage-audit`](skills/leakage-audit/SKILL.md) | go / fix-first / stop | a `go` is overridden if any hard probe fails |
| 7 | Reporter | [`skills/reporting`](skills/reporting/SKILL.md) | narrative only | every number in the report comes from code |

The verdict style of the critic (decision contract plus go / fix-first / stop) is adapted from
[Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills).
The stage separation follows the agent roles in
[business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team).

## 2. Anti-reward-hacking safeguards

| Requirement | How it is enforced | Where |
|---|---|---|
| No leakage | All data-dependent steps (title vocabulary, median/mode imputation, scaling, one-hot categories) are inside one `Pipeline` and refit on every CV training fold | `dsagents/features.py` |
| Pipeline | `Pipeline([features → ColumnTransformer → model])`; the critic's `pipeline_integrity` probe checks this structure | `features.py`, `tools.run_probes` |
| Stratified split | One `train_test_split(stratify=y, random_state=42)` happens before any agent runs. Agents never receive test rows | `dsagents/data.py` |
| Honest hold-out | The test split sits in a `TestVault` that raises an error unless the verdict is `go`, and it can be opened **once** | `data.TestVault` |
| Honest CV | Nested CV: a 3-fold inner GridSearch tunes hyper-parameters and a 5-fold outer loop estimates performance | `tools.evaluate_candidates` |
| Baseline | `dummy_most_frequent`, `dummy_stratified` and logistic regression are mandatory; the `beats_baseline` probe requires a gain of at least 0.05 | `features.MANDATORY`, probes |
| Multi-metric | Accuracy, balanced accuracy, F1, ROC-AUC, average precision and Brier score are reported for every model, both in CV and on the hold-out | `tools.SCORING` |
| Metric shopping | The primary metric is fixed by the Planner before modeling and cannot change afterwards | `orchestrator.guard_plan` |
| Target proxies | Probes: single-feature CV AUC ≥ 0.97, identifier scan, shuffled-label test (AUC on permuted labels must be ≤ 0.60) | `tools.run_probes` |
| LLM over-confidence | If the critic LLM says `go` while a hard probe fails, the code downgrades the verdict to `fix-first` | `orchestrator.execute` |

`tests/test_guards.py` checks these properties, including one test where the critic LLM is
replaced by a stub that always answers `go`. The leak is still blocked before the vault opens.

## 3. Results

Hold-out numbers are from a single evaluation on the locked 20% test split (threshold 0.5).
CV numbers are nested 5-fold estimates on the training split.

**Table 1.** Reference results with the offline rule-based backend (`runs/offline/`).

| Dataset | n (train / test) | Primary metric | Selected model | CV ROC-AUC | Hold-out ROC-AUC | Hold-out bal. acc. | Hold-out F1 | Dummy ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Titanic | 712 / 179 | ROC-AUC | logistic regression | 0.872 ± 0.018 | 0.871 | 0.828 | 0.788 | 0.485 |
| Adult | 39,073 / 9,769 | ROC-AUC | hist. gradient boosting | 0.927 | 0.930 | 0.806 | 0.722 | 0.501 |

**Table 2.** Cohere runs (`command-a-03-2025`; `runs/titanic/`, `runs/adult/`).

| Dataset | Primary metric (Planner) | Selected model | CV primary | Hold-out primary | CV ROC-AUC | Hold-out ROC-AUC | Hold-out bal. acc. | Dummy ROC-AUC | Critic | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|
| Titanic | ROC-AUC | hist. gradient boosting | 0.886 ± 0.021 | 0.834 | 0.886 ± 0.021 | 0.834 | 0.799 | 0.485 | GO (round 0) | 8 |
| Adult | average precision | hist. gradient boosting | 0.818 ± 0.003 | 0.825 | 0.924 ± 0.001 | 0.927 | 0.792 | 0.501 | GO (round 0) | 8 |

The two backends make different choices from the same skills. On Titanic the offline backend
applied the one-standard-deviation simplicity rule and kept logistic regression. The Cohere
Modeler selected gradient boosting even though its CV ROC-AUC (0.886 ± 0.021) is within one
standard deviation of logistic regression (0.875 ± 0.019); its written rationale misstates the
rule. The hold-out result favours the simpler model: gradient boosting scored 0.834 and logistic
regression 0.868 on the same test split. The hold-out ROC-AUC of the selected model is 0.05 below
its CV estimate, and the report states this gap rather than hiding it.

On Adult (24% positive class) the Cohere Planner chose average precision as the primary metric,
following the planning skill's guidance for imbalanced targets. The hold-out scores match the CV
estimates closely (average precision 0.825 vs 0.818 ± 0.003).

### Leak-injection demonstration

`--inject-leak` adds a column `aux_score = 0.8·y + noise`, a noisy copy of the label.
With the offline backend, every model reaches a CV ROC-AUC of about 1.00 in round 0. The
critic's `single_feature_auc` probe flags the column (AUC 1.00 on its own), the verdict is
`fix-first`, the orchestrator blocks the column, and stages 2–6 run again. Round 1 passes every
probe, and only then is the test split opened
([`runs/offline/titanic_leak_demo/report.md`](runs/offline/titanic_leak_demo/report.md)).

With the Cohere backend the leak never reached the critic. In a first run the column was named
`leak_score`, and the Planner excluded it by name. After renaming it to `aux_score`, the Planner
still excluded it as a column that "suggests it is recorded after the outcome", and the Profiler
independently marked it for dropping because a continuous noisy column has a unique ratio close
to 1.0 and looks like an identifier. The critic then audited the remaining features, every probe
passed (highest single-feature AUC: `Sex`, 0.77), and the hold-out ROC-AUC was 0.824
([`runs/titanic_leak_demo/report.md`](runs/titanic_leak_demo/report.md)).

The two backends therefore show two layers of the same defence. The LLM agents removed the
suspicious column early, and when a leak does reach modeling (offline run), the critic's
statistical probes block it before the test split is opened. `tests/test_guards.py` covers the
case where the critic itself is careless: a critic stub that always answers `go` still cannot
release the test split while the leak is present.

## 4. Repository layout

```
skills/<name>/SKILL.md     seven skills (agent system prompts + decision contracts)
dsagents/
  llm.py                   Cohere backend + offline rule-based backend
  agent.py                 Agent = SKILL.md + JSON contract + transcript logging
  data.py                  loading, stratified split, TestVault, leak injection
  features.py              fold-safe FeatureBuilder, ColumnTransformer, model zoo
  tools.py                 profiling, EDA plots, nested CV, critic probes, hold-out
  orchestrator.py          agent order, guards, fix-first loop
  report.py                report.md assembly
run_pipeline.py            CLI entry point
runs/<dataset>/            artifacts per run (see below)
tests/test_guards.py       tests of the safeguards
data/                      titanic.csv, adult.csv
```

Each run folder contains `01_plan.json … 09_holdout_metrics.json`, `figures/`,
`report.md`, `run_manifest.json`, and `agent_transcript.jsonl`, which records every prompt
and raw LLM response.

## 5. How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then paste your Cohere trial key into .env
python -m pytest -q           # safeguard tests (offline, about 1 minute)
python run_pipeline.py --dataset titanic
python run_pipeline.py --dataset adult                  # about 4–8 minutes (nested CV on 39k rows)
python run_pipeline.py --dataset titanic --inject-leak  # critic demo
python run_pipeline.py --dataset titanic --backend offline   # no API key needed
```

A Cohere trial key is free and allows 1,000 calls per month at 20 chat calls per minute.
One run uses 8–12 calls, and the client waits 3.5 s between calls to stay under the
per-minute limit.

## 6. Limitations

- Agents choose from fixed menus (cleaning actions, feature ops, models) and do not write
  arbitrary code. This keeps decisions auditable and fold-safe, but limits creativity.
- The leakage probes catch proxies that are strong on their own; a leak spread across many
  weak features could pass the single-feature test. The shuffled-label test only partly covers this case.
- Both datasets include sensitive attributes (sex, race). No fairness audit is performed.
- The default 0.5 decision threshold is used; threshold tuning would need its own validation split.
- LLM agents can misapply a written rule. The Cohere Modeler misapplied the simplicity rule on
  Titanic (Section 3). Rules that matter for validity are enforced in code; the selection rule is
  currently advisory and could be moved into the orchestrator's guards.

