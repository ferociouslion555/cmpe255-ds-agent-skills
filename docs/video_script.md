# Video outline (target 10–12 minutes)

Record your screen with VS Code (or GitHub) and a terminal side by side.

| Time | Show | Say (key points) |
|---|---|---|
| 0:00–0:45 | README title + Table of agents | Goal: full data science workflow with SKILL.md skills and LLM agents, without reward hacking. Cohere `command-a-03-2025`, free trial key. |
| 0:45–2:30 | Open `skills/planning`, `feature-engineering`, `leakage-audit` SKILL.md | Each skill has a role, inputs, decision rules, a JSON output contract and an anti-patterns list. The skill file is the agent's system prompt. Point out the whitelist of feature ops and the probe table. |
| 2:30–4:00 | `dsagents/orchestrator.py` (guards) and `data.py` (TestVault) | Agents propose; code enforces. Show `guard_features`, the override where a `go` with hard failures becomes `fix-first`, and `TestVault.release()` raising unless verdict is `go` and only once. |
| 4:00–6:00 | Terminal: `python run_pipeline.py --dataset titanic` | Narrate the log lines: split → plan → profiling → EDA → features → nested CV → selection → critic GO → vault released → hold-out. Open `agent_transcript.jsonl` and show one real Cohere response. |
| 6:00–7:30 | `runs/titanic/report.md` | Tables 4–6: dummy baselines, six metrics, CV mean ± std vs hold-out. Explain why the simpler model was preferred if that happened. Show the ROC figure. |
| 7:30–9:00 | Terminal: `--inject-leak` run, then its report | Round 0: CV AUC ≈ 1.0 — looks great, but the critic flags `aux_score` (single-feature AUC 1.00), verdict FIX-FIRST, column blocked, round 1 GO. Test split opened only after the fix. |
| 9:00–10:00 | `runs/adult/report.md` | Same skills, different dataset: imbalanced classes (24% positive), so threshold-free primary metric; gradient boosting selected; hold-out close to CV. |
| 10:00–11:00 | `pytest -q` output (pytest.ini sets the import path) | Tests prove the vault is single-use, titles are learned in fit only, and a critic that always says `go` still cannot approve a leak. |
| 11:00–11:30 | README limitations | Menu-based agents, multi-feature leaks, no fairness audit, fixed 0.5 threshold. |
