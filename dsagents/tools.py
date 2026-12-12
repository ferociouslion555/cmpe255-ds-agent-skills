"""Deterministic tools the agents rely on. Everything here sees the training split only,
except ``holdout_evaluation``, which receives data released by the TestVault."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .data import SEED
from .features import ALLOWED_OPS, FeatureBuilder, make_pipeline

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": False,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})

SCORING = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1",
           "roc_auc": "roc_auc", "average_precision": "average_precision",
           "brier": "neg_brier_score"}
METRICS = list(SCORING)


# ---------------------------------------------------------------- profiling / EDA
def profile(X: pd.DataFrame) -> dict:
    out = {}
    n = len(X)
    for c in X.columns:
        s = X[c]
        num = pd.api.types.is_numeric_dtype(s)
        d = {"dtype": str(s.dtype), "is_numeric": bool(num),
             "missing_pct": round(100 * s.isna().mean(), 2),
             "n_unique": int(s.nunique()), "unique_ratio": round(s.nunique() / n, 3),
             "top_values": {str(k): int(v) for k, v in s.value_counts().head(5).items()}}
        if num:
            d.update({k: round(float(v), 3) for k, v in s.describe()[["mean", "std", "min", "50%", "max"]].items()})
        out[c] = d
    return out


def eda(X: pd.DataFrame, y: pd.Series, column_actions: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    num = [c for c, a in column_actions.items() if a == "numeric"]
    cat = [c for c, a in column_actions.items() if a == "categorical"]
    rates = {}
    for c in cat:
        g = y.groupby(X[c].fillna("missing")).agg(["mean", "size"]).sort_values("size", ascending=False).head(8)
        rates[c] = {str(k): round(float(v), 3) for k, v in g["mean"].items()}
    by_class = {c: {"mean_neg": round(float(X.loc[y == 0, c].mean()), 3),
                    "mean_pos": round(float(X.loc[y == 1, c].mean()), 3)} for c in num}
    pbis = {}
    for c in num:
        v = X[c].fillna(X[c].median())
        pbis[c] = round(float(np.corrcoef(v, y)[0, 1]), 3) if v.std() > 0 else 0.0

    plots = []
    show_cat = cat[:4]
    if show_cat:
        fig, axes = plt.subplots(1, len(show_cat), figsize=(3.2 * len(show_cat), 2.6))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, show_cat):
            r = pd.Series(rates[c])
            ax.bar(range(len(r)), r.values, color="white", edgecolor="black", hatch="//")
            ax.set_xticks(range(len(r)), [k[:10] for k in r.index], rotation=45, ha="right")
            ax.set_title(c); ax.set_ylim(0, 1)
        axes[0].set_ylabel("positive rate (train)")
        fig.savefig(out_dir / "target_rate_by_category.png"); plt.close(fig)
        plots.append("target_rate_by_category.png")
    show_num = sorted(num, key=lambda c: -abs(pbis[c]))[:4]
    if show_num:
        fig, axes = plt.subplots(1, len(show_num), figsize=(3.2 * len(show_num), 2.6))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, show_num):
            v = X[c].dropna()
            bins = np.histogram_bin_edges(v, bins=25)
            ax.hist(X.loc[y == 0, c].dropna(), bins=bins, histtype="step", color="black",
                    linestyle="-", density=True, label="negative")
            ax.hist(X.loc[y == 1, c].dropna(), bins=bins, histtype="step", color="black",
                    linestyle="--", density=True, label="positive")
            ax.set_title(c); ax.set_yticks([])
        axes[0].legend(frameon=False)
        fig.savefig(out_dir / "numeric_by_class.png"); plt.close(fig)
        plots.append("numeric_by_class.png")
    return {"target_rate_by_category": rates, "numeric_by_class": by_class,
            "point_biserial": pbis, "plots": plots}


# ---------------------------------------------------------------- modeling
def outer_cv(plan):
    return StratifiedKFold(n_splits=plan["cv"].get("n_splits", 5), shuffle=True, random_state=SEED)


def evaluate_candidates(X, y, fs, candidates, plan) -> tuple[list[dict], dict]:
    """Nested CV: inner GridSearch (3-fold) for tuning, outer StratifiedKFold for estimation."""
    rows, fitted = [], {}
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
    for key in candidates:
        if key == "svc_rbf" and len(y) > 15000:
            continue
        pipe, grid = make_pipeline(fs["spec"], fs["keep"], fs["num"], fs["cat"], key)
        est = GridSearchCV(pipe, grid, cv=inner, scoring=plan["primary_metric"], n_jobs=-1) if grid else pipe
        res = cross_validate(est, X, y, cv=outer_cv(plan), scoring=SCORING, n_jobs=1)
        row = {"model": key}
        for m in METRICS:
            vals = res[f"test_{m}"] * (-1 if m == "brier" else 1)
            row[f"{m}_mean"] = round(float(vals.mean()), 4)
            row[f"{m}_std"] = round(float(vals.std()), 4)
        rows.append(row)
        fitted[key] = (pipe, grid)
    return rows, fitted


def refit_on_train(pipe, grid, X, y, plan):
    if not grid:
        return clone(pipe).fit(X, y), {}
    gs = GridSearchCV(pipe, grid, cv=outer_cv(plan), scoring=plan["primary_metric"], n_jobs=-1).fit(X, y)
    return gs.best_estimator_, gs.best_params_


# ---------------------------------------------------------------- critic probes
def _single_feature_auc(Xf: pd.DataFrame, y, num, cat) -> dict:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    out = {}
    for c in num + cat:
        if c in num:
            p = Pipeline([("i", SimpleImputer(strategy="median")),
                          ("m", DecisionTreeClassifier(max_depth=3, random_state=SEED))])
        else:
            p = Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                          ("m", LogisticRegression(max_iter=1000))])
        out[c] = round(float(cross_val_score(p, Xf[[c]], y, cv=cv, scoring="roc_auc").mean()), 3)
    return out


def run_probes(X, y, fs, cv_rows, selected, best_pipe, vault, plan, target_name="target") -> dict:
    pm = plan["primary_metric"]
    row = {r["model"]: r for r in cv_rows}
    probes = {}

    probes["test_vault_untouched"] = {"hard": True, "passed": not vault.touched,
                                      "detail": f"access log length {len(vault.access_log)}"}

    ok = (isinstance(best_pipe, Pipeline)
          and [s for s, _ in best_pipe.steps] == ["features", "preprocess", "model"]
          and isinstance(best_pipe.named_steps["preprocess"], ColumnTransformer)
          and target_name not in fs["keep"]
          and all(f["op"] in ALLOWED_OPS for f in fs["spec"]))
    probes["pipeline_integrity"] = {"hard": True, "passed": bool(ok),
                                    "detail": "features -> ColumnTransformer -> model, fit per fold"}

    Xf = FeatureBuilder(fs["spec"], fs["keep"]).fit(X, y).transform(X)
    ratios = {c: Xf[c].nunique() / len(Xf) for c in fs["keep"]}
    ids = [c for c, r in ratios.items() if r > 0.95]
    probes["identifier_scan"] = {"hard": True, "passed": not ids, "offending_columns": ids,
                                 "detail": f"columns with unique_ratio>0.95: {ids}"}

    aucs = _single_feature_auc(Xf, y, fs["num"], fs["cat"])
    prox = [c for c, a in aucs.items() if a >= 0.97]
    top = dict(sorted(aucs.items(), key=lambda kv: -kv[1])[:5])
    probes["single_feature_auc"] = {"hard": True, "passed": not prox, "offending_columns": prox,
                                    "detail": f"top single-feature CV AUCs {top}"}

    rng = np.random.default_rng(SEED)
    y_perm = pd.Series(rng.permutation(y.values))
    perm_auc = float(cross_val_score(clone(best_pipe), X, y_perm,
                                     cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                     scoring="roc_auc").mean())
    probes["shuffled_label"] = {"hard": True, "passed": perm_auc <= 0.60,
                                "detail": f"ROC-AUC on permuted labels = {perm_auc:.3f} (chance ≈ 0.5)"}

    gain = row[selected][f"{pm}_mean"] - row["dummy_stratified"][f"{pm}_mean"]
    probes["beats_baseline"] = {"hard": True, "passed": gain >= 0.05,
                                "detail": f"{pm} gain over dummy_stratified = {gain:+.3f}"}

    sd = row[selected][f"{pm}_std"]
    probes["cv_stability"] = {"hard": False, "passed": sd <= 0.05, "detail": f"{pm} std = {sd:.3f}"}
    probes["multi_metric"] = {"hard": False, "passed": len(METRICS) >= 5,
                              "detail": f"{len(METRICS)} metrics: {METRICS}"}
    lr_gain = row[selected][f"{pm}_mean"] - row["logistic_regression"][f"{pm}_mean"]
    probes["suspicious_gain"] = {"hard": False, "passed": lr_gain <= 0.15,
                                 "detail": f"gain over logistic regression = {lr_gain:+.3f}"}
    return probes


# ---------------------------------------------------------------- hold-out
def _metrics(y, proba, thr=0.5) -> dict:
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba),
            "average_precision": average_precision_score(y, proba),
            "brier": brier_score_loss(y, proba)}


def holdout_evaluation(models: dict, X_te, y_te, out_dir: Path) -> dict:
    out, curves = {}, {}
    for name, pipe in models.items():
        proba = pipe.predict_proba(X_te)[:, 1]
        out[name] = {k: round(float(v), 4) for k, v in _metrics(y_te, proba).items()}
        if name == "selected":
            out[name]["confusion_matrix"] = confusion_matrix(y_te, (proba >= 0.5).astype(int)).tolist()
        curves[name] = roc_curve(y_te, proba)[:2]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    styles = {"selected": "-", "logistic_regression": "--", "dummy_stratified": ":"}
    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, color="black", linestyle=styles.get(name, "-."), label=name)
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out_dir / "holdout_roc.png"); plt.close(fig)
    return out


def cv_plot(cv_rows, pm, out_dir: Path):
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    names = [r["model"] for r in cv_rows]
    means = [r[f"{pm}_mean"] for r in cv_rows]
    sds = [r[f"{pm}_std"] for r in cv_rows]
    ax.errorbar(means, range(len(names)), xerr=sds, fmt="o", color="black", capsize=3)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(f"{pm} (5-fold CV on train, mean ± std)")
    fig.savefig(out_dir / "cv_comparison.png"); plt.close(fig)
