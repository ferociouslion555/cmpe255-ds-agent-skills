"""Assemble report.md from run artifacts. Numbers come from code; prose comes from the Reporter agent."""
from __future__ import annotations

from pathlib import Path

from .tools import METRICS


def _table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(out: Path, plan, actions, eda, fs, cv_rows, selected, best_params, audit,
                 holdout, rep, manifest, events):
    pm = plan["primary_metric"]
    L = [f"# Run report: {manifest['dataset']}" + (" (leak-injection demo)" if manifest["inject_leak"] else ""),
         "",
         f"Backend: `{manifest['backend']}` / `{manifest['model']}` · LLM calls: {manifest['llm_calls']} · "
         f"seed {manifest['seed']} · scikit-learn {manifest['sklearn']} · runtime {manifest['runtime_s']} s",
         "", "## Summary", "", rep.get("summary", ""), "",
         "## Table 1. Task contract (Planner)", "",
         _table([["primary metric (fixed before modeling)", pm],
                 ["secondary metrics", ", ".join(METRICS)],
                 ["split", plan.get("split_policy", "")],
                 ["CV", "StratifiedKFold(5, shuffle=True); inner 3-fold GridSearch for tuning"],
                 ["excluded a priori", ", ".join(e["column"] for e in plan["exclude_columns"] if isinstance(e, dict)) or "none"]],
                ["item", "value"]),
         "", "## Table 2. Column handling (Profiler, enforced by guards)", "",
         _table([[c, a] for c, a in actions.items()], ["column", "action"]),
         "", "## EDA findings (training split only)", ""]
    for f in eda.get("findings", []):
        L.append(f"- {f.get('statement','')} — *{f.get('evidence','')}*")
    for p in eda.get("stats", {}).get("plots", []):
        L.append(f"\n![{p}](figures/{p})")
    L += ["", "## Table 3. Engineered features (all fit inside the Pipeline)", "",
          _table([[f["name"], f["op"], f.get("columns", f.get("column")), f["type"], f.get("why", "")] for f in fs["spec"]]
                 or [["(none)", "", "", "", ""]], ["feature", "op", "input", "type", "justification"]),
          "", f"## Table 4. Nested cross-validation on the training split (mean ± std, {len(cv_rows)} models)", ""]
    rows = [[r["model"] + (" **(selected)**" if r["model"] == selected else "")] +
            [f"{r[m + '_mean']:.3f} ± {r[m + '_std']:.3f}" for m in METRICS] for r in cv_rows]
    L += [_table(rows, ["model"] + METRICS), "", "Brier score: lower is better; all others: higher is better.",
          "", "![cv](figures/cv_comparison.png)", "",
          f"Selected hyper-parameters (refit on full training split): `{best_params}`", "",
          f"## Table 5. Critic probes (final round {audit['round']}) → verdict **{audit['enforced_verdict'].upper()}**", "",
          _table([[k, "hard" if v["hard"] else "soft", "pass" if v["passed"] else "**FAIL**", v["detail"]]
                  for k, v in audit["probes"].items()], ["probe", "type", "result", "detail"]),
          "", f"Critic notes: {audit['critic_output'].get('notes', '')}", ""]
    if holdout:
        L += ["## Table 6. Hold-out test split (single evaluation, threshold 0.5)", "",
              _table([[n] + [f"{v[m]:.3f}" for m in METRICS] for n, v in holdout.items()], ["model"] + METRICS),
              "", f"Confusion matrix (selected) [[TN, FP], [FN, TP]]: `{holdout['selected']['confusion_matrix']}`",
              "", "![roc](figures/holdout_roc.png)", "",
              "## CV estimate vs hold-out", "", rep.get("cv_vs_holdout", ""), ""]
    else:
        L += ["## Hold-out", "", "The test split was **not** opened because the critic did not return `go`.", ""]
    for title, key in (("Key drivers", "key_drivers"), ("Limitations", "limitations"), ("Next steps", "next_steps")):
        if rep.get(key):
            L += [f"## {title}", ""] + [f"- {x}" for x in rep[key]] + [""]
    L += ["## Orchestrator log", "", "```"] + [f"[{e['t']:>6.1f}s] {e['stage']:<17} {e['msg']}" for e in events] + ["```", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
