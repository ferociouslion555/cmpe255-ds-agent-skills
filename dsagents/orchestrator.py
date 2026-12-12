"""Orchestrator: runs the agents in order, validates every LLM proposal against hard guards,
and owns the test vault. LLM agents propose; code enforces."""
from __future__ import annotations

import json
import re
import platform
import time
from pathlib import Path

import pandas as pd
import sklearn

from . import data as D
from . import tools as T
from .agent import Agent, _jsonable
from .features import ALLOWED_OPS, MANDATORY, MODEL_ZOO

ALLOWED_PRIMARY = {"roc_auc", "balanced_accuracy", "f1", "average_precision"}
MAX_REVISIONS = 2


class Run:
    def __init__(self, dataset: str, llm, out_root: Path, inject_leak: bool = False):
        self.dataset, self.llm, self.inject = dataset, llm, inject_leak
        tag = dataset + ("_leak_demo" if inject_leak else "")
        self.out = out_root / tag
        self.out.mkdir(parents=True, exist_ok=True)
        self.transcript = self.out / "agent_transcript.jsonl"
        self.transcript.unlink(missing_ok=True)
        self.events: list[dict] = []
        mk = lambda k, s: Agent(k, s, llm, self.transcript)
        self.planner = mk("planner", "planning")
        self.profiler = mk("profiler", "data-profiling")
        self.eda_agent = mk("eda", "eda")
        self.fe = mk("feature_engineer", "feature-engineering")
        self.modeler = mk("modeler", "modeling")
        self.critic = mk("critic", "leakage-audit")
        self.reporter = mk("reporter", "reporting")

    # ------------------------------------------------------------------ helpers
    def log(self, stage: str, msg: str, **kw):
        e = {"t": round(time.time() - self.t0, 1), "stage": stage, "msg": msg, **kw}
        self.events.append(e)
        print(f"[{e['t']:>6.1f}s] {stage:<17} {msg}")

    def save(self, name: str, obj):
        (self.out / name).write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8")

    # ------------------------------------------------------------------ guards
    def guard_plan(self, plan: dict) -> dict:
        if plan.get("primary_metric") not in ALLOWED_PRIMARY:
            self.log("guard", f"primary metric {plan.get('primary_metric')!r} not allowed -> roc_auc")
            plan["primary_metric"] = "roc_auc"
        plan["cv"] = {"strategy": "StratifiedKFold", "n_splits": 5, "shuffle": True}
        plan.setdefault("exclude_columns", [])
        return plan

    def guard_actions(self, actions: dict, prof: dict, plan: dict, blocked: set) -> dict:
        fixed = {}
        excl = {e["column"] for e in plan["exclude_columns"] if isinstance(e, dict)}
        for c, s in prof.items():
            a = actions.get(c)
            if a not in {"numeric", "categorical", "drop"}:
                a = "numeric" if s["is_numeric"] else ("drop" if s["n_unique"] > 50 else "categorical")
                self.log("guard", f"no valid action for {c} -> {a}")
            if a == "numeric" and not s["is_numeric"]:
                a = "categorical"
            if c in excl or c in blocked:
                if a != "drop":
                    self.log("guard", f"{c} is excluded/blocked -> drop")
                a = "drop"
            fixed[c] = a
        return fixed

    def guard_features(self, out: dict, raw_cols: list[str], actions: dict, blocked: set) -> dict:
        spec, names = [], set()
        for f in out.get("features", [])[:5]:
            op = f.get("op")
            inputs = f.get("columns") or ([f["column"]] if f.get("column") else [])
            name = f.get("name") or f"{op}_{'_'.join(inputs)}"
            reason = None
            if op not in ALLOWED_OPS:
                reason = "op not in whitelist"
            elif not inputs or any(c not in raw_cols for c in inputs):
                reason = "unknown input column"
            elif any(c in blocked for c in inputs):
                reason = "uses a column blocked by the critic"
            elif op in {"sum_cols", "diff_cols", "log1p"} and any(actions.get(c) == "categorical" for c in inputs):
                reason = "numeric op on categorical column"
            elif op == "diff_cols" and len(inputs) != 2:
                reason = "diff_cols needs two columns"
            elif name in raw_cols or name in names:
                reason = "name collides with an existing column"
            if reason:
                self.log("guard", f"rejected feature {f} ({reason})")
                continue
            ftype = "categorical" if op == "title_from_text" else "numeric"
            g = {"op": op, "name": name, "type": ftype, "why": f.get("why", "")}
            g.update({"columns": inputs} if op in {"sum_cols", "diff_cols"} else {"column": inputs[0]})
            spec.append(g); names.add(name)
        drop_after = set(out.get("drop_after_engineering", []))
        num = [c for c, a in actions.items() if a == "numeric" and c not in drop_after]
        cat = [c for c, a in actions.items() if a == "categorical" and c not in drop_after]
        num += [f["name"] for f in spec if f["type"] == "numeric"]
        cat += [f["name"] for f in spec if f["type"] == "categorical"]
        return {"spec": spec, "num": num, "cat": cat, "keep": num + cat,
                "rationale": out.get("rationale", "")}

    def guard_candidates(self, cands: list) -> list:
        cands = [c for c in cands if c in MODEL_ZOO]
        for m in MANDATORY:
            if m not in cands:
                self.log("guard", f"mandatory baseline {m} added")
                cands.insert(0, m)
        return list(dict.fromkeys(cands))

    # ------------------------------------------------------------------ main
    def execute(self) -> dict:
        self.t0 = time.time()
        X, y = D.load(self.dataset)
        if self.inject:
            X = D.inject_leak(X, y)
            self.log("setup", f"DEMO: injected {D.LEAK_COL} = 0.8*y + noise")
        X_tr, y_tr, vault = D.split(X, y)
        self.log("split", f"stratified 80/20 split, seed {D.SEED}: train {len(y_tr)}, test {vault.n} (locked)")

        bal = {str(k): round(float(v), 3) for k, v in y_tr.value_counts(normalize=True).items()}
        plan = self.guard_plan(self.planner.run({
            "dataset_name": self.dataset, "target": D.DATASETS[self.dataset]["target"],
            "positive_class": D.DATASETS[self.dataset]["positive"],
            "columns": [{"name": c, "dtype": str(t)} for c, t in X_tr.dtypes.items()],
            "class_balance": bal, "n_train": len(y_tr), "n_test": vault.n},
            ["primary_metric", "exclude_columns"]))
        self.save("01_plan.json", plan)
        self.log("planner", f"primary metric = {plan['primary_metric']}; "
                            f"excluded {[e['column'] for e in plan['exclude_columns'] if isinstance(e, dict)]}")

        prof = T.profile(X_tr)
        self.save("02_profile.json", prof)
        blocked: set[str] = set()
        feedback = None
        revision = 0
        eda_out = None
        while True:
            pr = self.profiler.run({"profile": prof, "plan": plan, "critic_feedback": feedback,
                                    "blocked_columns": sorted(blocked)}, ["column_actions"])
            actions = self.guard_actions(pr.get("column_actions", {}), prof, plan, blocked)
            self.save("03_cleaning.json", {"agent_output": pr, "enforced_actions": actions})
            self.log("profiler", f"keep numeric {[c for c,a in actions.items() if a=='numeric']}, "
                                 f"categorical {[c for c,a in actions.items() if a=='categorical']}")

            if eda_out is None:
                stats = T.eda(X_tr, y_tr, actions, self.out / "figures")
                eda_out = self.eda_agent.run(stats, ["findings"])
                eda_out["stats"] = stats
                self.save("04_eda.json", eda_out)
                self.log("eda", f"{len(eda_out.get('findings', []))} findings; "
                                f"leakage suspects {eda_out.get('leakage_suspects', [])}")

            fe_out = self.fe.run({"column_actions": actions, "findings": eda_out.get("findings", []),
                                  "feature_ideas": eda_out.get("feature_ideas", []) + pr.get("requests_for_feature_engineer", []),
                                  "available_columns": list(X_tr.columns), "blocked_columns": sorted(blocked),
                                  "critic_feedback": feedback}, ["features"])
            fs = self.guard_features(fe_out, list(X_tr.columns), actions, blocked)
            self.save("05_features.json", {"agent_output": fe_out, "enforced_spec": fs})
            self.log("feature_engineer", f"features {[f['name'] for f in fs['spec']]}")

            m1 = self.modeler.run({"plan": plan, "feature_spec": fs, "n_train": len(y_tr),
                                   "class_balance": bal, "critic_feedback": feedback}, ["candidates"])
            cands = self.guard_candidates(m1.get("candidates", []))
            self.log("modeler", f"candidates {cands}; running nested CV ...")
            cv_rows, fitted = T.evaluate_candidates(X_tr, y_tr, fs, cands, plan)
            pd.DataFrame(cv_rows).to_csv(self.out / "06_cv_results.csv", index=False)
            T.cv_plot(cv_rows, plan["primary_metric"], self.out / "figures")

            m2 = self.modeler.run({"plan": plan, "cv_results": cv_rows}, ["selected"])
            selected = m2.get("selected")
            valid = [r["model"] for r in cv_rows if not r["model"].startswith("dummy")]
            if selected not in valid:
                pm = plan["primary_metric"]
                selected = max((r for r in cv_rows if r["model"] in valid), key=lambda r: r[f"{pm}_mean"])["model"]
                self.log("guard", f"invalid selection -> {selected}")
            self.save("07_model_selection.json", {"candidates_output": m1, "selection_output": m2,
                                                  "selected": selected})
            self.log("modeler", f"selected {selected}")

            pipe, grid = fitted[selected]
            best_pipe, best_params = T.refit_on_train(pipe, grid, X_tr, y_tr, plan)
            probes = T.run_probes(X_tr, y_tr, fs, cv_rows, selected, best_pipe, vault, plan)
            crit = self.critic.run({"probes": probes, "selected": selected, "revision_round": revision,
                                    "max_revisions": MAX_REVISIONS}, ["verdict"])
            hard_fail = [k for k, v in probes.items() if v["hard"] and not v["passed"]]
            verdict = crit.get("verdict")
            if hard_fail and verdict == "go":
                self.log("guard", f"critic said go with hard failures {hard_fail} -> fix-first")
                verdict = "fix-first"
            if any(k in hard_fail for k in ("test_vault_untouched", "pipeline_integrity")):
                verdict = "stop"
            if verdict not in {"go", "fix-first", "stop"}:
                verdict = "fix-first" if hard_fail else "go"
            if verdict == "fix-first" and revision >= MAX_REVISIONS:
                verdict = "stop"
            audit = {"round": revision, "selected": selected, "cv_results": cv_rows, "probes": probes, "critic_output": crit, "enforced_verdict": verdict}
            self.save(f"08_audit_round{revision}.json", audit)
            self.log("critic", f"round {revision}: verdict = {verdict.upper()}; hard failures {hard_fail}")

            if verdict != "fix-first":
                break
            offending = {c for k in hard_fail for c in probes[k].get("offending_columns", [])}
            for fx in crit.get("required_fixes", []):
                act = str(fx.get("action", "")) if isinstance(fx, dict) else str(fx)
                for c in X_tr.columns:
                    if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", act):
                        offending.add(c)
            if not offending:
                self.log("critic", "no column-level fix available -> stop")
                verdict = "stop"; break
            blocked |= offending
            feedback = {"failed_probes": hard_fail, "required_fixes": crit.get("required_fixes", []),
                        "blocked_columns": sorted(blocked)}
            revision += 1
            self.log("orchestrator", f"revision {revision}: blocking {sorted(offending)} and re-running stages 2-6")

        holdout = None
        if verdict == "go":
            X_te, y_te = vault.release(verdict, requested_by="orchestrator")
            self.log("vault", "test split released (1st and only access)")
            models = {"selected": best_pipe}
            for k in ("logistic_regression", "dummy_stratified"):
                if k != selected:
                    p, g = fitted[k]
                    models[k] = T.refit_on_train(p, g, X_tr, y_tr, plan)[0]
            holdout = T.holdout_evaluation(models, X_te, y_te, self.out / "figures")
            self.save("09_holdout_metrics.json", {"selected_model": selected, "best_params": best_params,
                                                  "threshold": 0.5, "metrics": holdout})
            pm = plan["primary_metric"]
            self.log("holdout", f"{selected}: {pm} = {holdout['selected'][pm]:.4f}")
        else:
            self.log("vault", "test split NOT released (verdict is not go)")

        rep = self.reporter.run({"plan": plan, "eda_findings": eda_out.get("findings", []),
                                 "feature_spec": fs, "cv_results": cv_rows, "selected": selected,
                                 "audit": {"verdict": verdict, "critic": crit},
                                 "holdout_metrics": holdout or {"note": "not evaluated"}},
                                ["summary"]) if holdout else {
            "summary": f"Run stopped by the critic (verdict {verdict}); no hold-out score is reported.",
            "cv_vs_holdout": "n/a", "key_drivers": [], "limitations": [], "next_steps": []}
        manifest = {"dataset": self.dataset, "inject_leak": self.inject, "backend": self.llm.name,
                    "model": self.llm.model, "llm_calls": self.llm.calls, "seed": D.SEED,
                    "python": platform.python_version(), "sklearn": sklearn.__version__,
                    "revisions": revision, "verdict": verdict, "selected": selected,
                    "vault_access_log": vault.access_log, "runtime_s": round(time.time() - self.t0, 1)}
        self.save("run_manifest.json", manifest)
        self.save("events.json", self.events)
        from .report import write_report
        write_report(self.out, plan, actions, eda_out, fs, cv_rows, selected, best_params,
                     audit, holdout, rep, manifest, self.events)
        self.log("done", f"artifacts in {self.out}")
        return manifest
