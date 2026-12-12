"""LLM backends.

* ``CohereLLM`` calls the Cohere Chat API (v2) with JSON output. This is the
  backend used for the graded runs.
* ``OfflineLLM`` is a deterministic rule-based stand-in that follows the same
  SKILL.md contracts. It exists only so the pipeline and its tests can run
  without an API key (for example in CI). Runs record which backend was used.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any


class LLMError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    """Parse the first JSON object in ``text`` (tolerates ```json fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError(f"No JSON object in response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


class CohereLLM:
    name = "cohere"

    def __init__(self, model: str | None = None, temperature: float = 0.2,
                 min_interval_s: float = 3.5, max_retries: int = 4):
        try:
            import cohere  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise LLMError("pip install cohere") from exc
        key = os.environ.get("COHERE_API_KEY") or os.environ.get("CO_API_KEY")
        if not key:
            raise LLMError("Set COHERE_API_KEY (free trial key from dashboard.cohere.com/api-keys).")
        import cohere
        self.client = cohere.ClientV2(api_key=key)
        self.model = model or os.environ.get("COHERE_MODEL", "command-a-03-2025")
        self.temperature = temperature
        self.min_interval_s = min_interval_s  # trial keys: 20 chat calls / minute
        self.max_retries = max_retries
        self._last_call = 0.0
        self.calls = 0

    def chat_json(self, system: str, user: str, agent_key: str, payload: dict) -> tuple[dict, str]:
        wait = self.min_interval_s - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self._last_call = time.time()
                res = self.client.chat(
                    model=self.model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    temperature=self.temperature,
                    seed=42,
                )
                self.calls += 1
                raw = "".join(getattr(c, "text", "") for c in res.message.content)
                return _extract_json(raw), raw
            except Exception as exc:  # rate limit, transient network, bad JSON
                last_exc = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        raise LLMError(f"Cohere call failed after {self.max_retries} attempts: {last_exc}")


class OfflineLLM:
    """Deterministic stand-in that applies the decision rules written in each SKILL.md."""

    name = "offline-rules"
    model = "rules-v1"

    def __init__(self):
        self.calls = 0

    def chat_json(self, system: str, user: str, agent_key: str, payload: dict) -> tuple[dict, str]:
        self.calls += 1
        fn = getattr(self, f"_{agent_key}")
        out = fn(payload)
        return out, json.dumps(out)

    # ---- one method per agent, mirroring the SKILL.md rules ----
    def _planner(self, p: dict) -> dict:
        minority = min(p["class_balance"].values())
        metric = "roc_auc" if minority >= 0.2 else "average_precision"
        excl = []
        for c in p["columns"]:
            name = c["name"].lower()
            if name.endswith("id") or name in {"ticket", "name"}:
                excl.append({"column": c["name"], "reason": "identifier or free-text key"})
            if name in {"boat", "body"}:
                excl.append({"column": c["name"], "reason": "recorded after the outcome"})
        return {
            "problem_type": "binary_classification",
            "primary_metric": metric,
            "secondary_metrics": ["accuracy", "balanced_accuracy", "f1", "roc_auc",
                                  "average_precision", "brier"],
            "cv": {"strategy": "StratifiedKFold", "n_splits": 5, "shuffle": True},
            "split_policy": "one-time stratified 80/20 split; test split locked until critic verdict = go",
            "exclude_columns": excl,
            "risks": [f"minority class share {minority:.2f}"],
            "rationale": "Threshold-free primary metric because classes are imbalanced.",
        }

    def _profiler(self, p: dict) -> dict:
        excl = {e["column"] for e in p["plan"].get("exclude_columns", [])}
        actions, issues, reqs = {}, [], []
        for col, s in p["profile"].items():
            if col in excl:
                actions[col] = "drop"
            elif s["is_numeric"]:
                actions[col] = "drop" if s["missing_pct"] > 70 else "numeric"
            elif s["unique_ratio"] > 0.9 or s["n_unique"] > 50 or s["missing_pct"] > 70:
                actions[col] = "drop"
            else:
                actions[col] = "categorical"
            if s["missing_pct"] > 70:
                issues.append(f"{col} is {s['missing_pct']:.0f}% missing")
                reqs.append(f"missing_flag on {col}")
        return {"column_actions": actions, "issues": issues,
                "requests_for_feature_engineer": reqs,
                "rationale": "Applied the SKILL.md menu rules column by column."}

    def _eda(self, p: dict) -> dict:
        findings, suspects = [], []
        for col, r in sorted(p["point_biserial"].items(), key=lambda kv: -abs(kv[1]))[:3]:
            findings.append({"statement": f"{col} correlates with the target (r={r:+.2f})",
                             "evidence": "point-biserial r on train", "implication": "keep"})
            if abs(r) > 0.9:
                suspects.append(col)
        for col, rates in list(p["target_rate_by_category"].items())[:3]:
            spread = max(rates.values()) - min(rates.values())
            findings.append({"statement": f"positive rate varies across {col} levels (spread {spread:.2f})",
                             "evidence": "target rate by level", "implication": "keep"})
        return {"findings": findings, "leakage_suspects": suspects, "feature_ideas": []}

    def _feature_engineer(self, p: dict) -> dict:
        cols = set(p["available_columns"])
        feats = []
        if "Name" in cols:
            feats.append({"op": "title_from_text", "column": "Name", "name": "title",
                          "type": "categorical", "why": "honorific encodes sex/age/status"})
        if {"SibSp", "Parch"} <= cols:
            feats.append({"op": "sum_cols", "columns": ["SibSp", "Parch"], "name": "family_size",
                          "type": "numeric", "why": "travelling group size"})
        if "Cabin" in cols:
            feats.append({"op": "missing_flag", "column": "Cabin", "name": "cabin_missing",
                          "type": "numeric", "why": "cabin recorded mostly for upper classes"})
        if {"capital-gain", "capital-loss"} <= cols:
            feats.append({"op": "diff_cols", "columns": ["capital-gain", "capital-loss"],
                          "name": "capital_net", "type": "numeric", "why": "net capital income"})
            feats.append({"op": "log1p", "column": "capital-gain", "name": "log_capital_gain",
                          "type": "numeric", "why": "heavy right tail"})
        return {"features": feats, "drop_after_engineering": [],
                "rationale": "Small set of fold-safe features tied to EDA findings."}

    def _modeler(self, p: dict) -> dict:
        if "cv_results" in p:
            pm = p["plan"]["primary_metric"]
            rows = [r for r in p["cv_results"] if not r["model"].startswith("dummy")]
            rows.sort(key=lambda r: -r[f"{pm}_mean"])
            best = rows[0]
            order = ["logistic_regression", "svc_rbf", "random_forest", "hist_gradient_boosting"]
            close = [r for r in rows if best[f"{pm}_mean"] - r[f"{pm}_mean"] <= best[f"{pm}_std"]]
            pick = min(close, key=lambda r: order.index(r["model"]))
            return {"selected": pick["model"], "runner_up": rows[1]["model"] if len(rows) > 1 else None,
                    "rationale": "Best mean primary metric with the one-std simplicity rule."}
        cands = ["dummy_most_frequent", "dummy_stratified", "logistic_regression",
                 "random_forest", "hist_gradient_boosting"]
        if p["n_train"] <= 15000:
            cands.append("svc_rbf")
        return {"candidates": cands, "rationale": "Baselines + linear + two tree ensembles."}

    def _critic(self, p: dict) -> dict:
        failed = [k for k, v in p["probes"].items() if v["hard"] and not v["passed"]]
        warns = [f"{k}: {v['detail']}" for k, v in p["probes"].items() if not v["hard"] and not v["passed"]]
        if any(k in failed for k in ("test_vault_untouched", "pipeline_integrity")):
            verdict = "stop"
        elif failed:
            verdict = "fix-first"
        else:
            verdict = "go"
        fixes = []
        for k in failed:
            for col in p["probes"][k].get("offending_columns", []):
                fixes.append({"agent": "profiler", "action": f"drop column {col}",
                              "reason": p["probes"][k]["detail"]})
        return {"verdict": verdict, "failed_probes": failed, "required_fixes": fixes,
                "warnings": warns, "notes": "Verdict follows the probe table in SKILL.md."}

    def _reporter(self, p: dict) -> dict:
        pm = p["plan"]["primary_metric"]
        h = p["holdout_metrics"]["selected"][pm]
        cv = [r for r in p["cv_results"] if r["model"] == p["selected"]][0]
        return {
            "summary": f"The selected {p['selected']} reached hold-out {pm} {h:.3f}.",
            "cv_vs_holdout": f"CV estimate {cv[pm + '_mean']:.3f} ± {cv[pm + '_std']:.3f}; hold-out {h:.3f}.",
            "key_drivers": [f["statement"] for f in p["eda_findings"][:3]],
            "limitations": ["Small or historical dataset", "Sensitive attributes present; fairness not audited",
                            "Default 0.5 threshold"],
            "next_steps": ["Calibrate probabilities", "Fairness audit by subgroup"],
        }


def make_llm(backend: str):
    if backend == "cohere":
        return CohereLLM()
    if backend == "offline":
        return OfflineLLM()
    raise ValueError(backend)
