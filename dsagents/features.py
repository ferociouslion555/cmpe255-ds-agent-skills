"""Fold-safe feature engineering and the model Pipeline.

Every data-dependent step (title vocabulary, imputation statistics, scaling,
one-hot categories) is learned in ``fit`` and therefore only on training folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .data import SEED

ALLOWED_OPS = {"title_from_text", "sum_cols", "missing_flag", "log1p", "diff_cols"}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Applies a validated list of whitelisted operations, then keeps ``keep_columns``."""

    def __init__(self, spec=None, keep_columns=None, rare_min_count: int = 10):
        self.spec = spec
        self.keep_columns = keep_columns
        self.rare_min_count = rare_min_count

    @staticmethod
    def _title(s: pd.Series) -> pd.Series:
        return s.astype(str).str.extract(r",\s*([^.]+)\.", expand=False).str.strip()

    def fit(self, X: pd.DataFrame, y=None):
        self.titles_ = {}
        for f in self.spec or []:
            if f["op"] == "title_from_text":
                counts = self._title(X[f["column"]]).value_counts()
                self.titles_[f["name"]] = set(counts[counts >= self.rare_min_count].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for f in self.spec or []:
            op, name = f["op"], f["name"]
            if op == "title_from_text":
                t = self._title(X[f["column"]])
                X[name] = t.where(t.isin(self.titles_[name]), "Rare")
            elif op == "sum_cols":
                X[name] = X[f["columns"]].sum(axis=1, min_count=1)
            elif op == "diff_cols":
                a, b = f["columns"]
                X[name] = X[a] - X[b]
            elif op == "missing_flag":
                X[name] = X[f["column"]].isna().astype(int)
            elif op == "log1p":
                X[name] = np.log1p(X[f["column"]].clip(lower=0))
        return X[self.keep_columns]


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)], remainder="drop")


MODEL_ZOO = {
    "dummy_most_frequent": (DummyClassifier(strategy="most_frequent"), {}),
    "dummy_stratified": (DummyClassifier(strategy="stratified", random_state=SEED), {}),
    "logistic_regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1.0, 10.0]}),
    "random_forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                      {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]}),
    "hist_gradient_boosting": (HistGradientBoostingClassifier(random_state=SEED),
                               {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, None]}),
    # SVC wrapped for probabilities (SVC(probability=True) is deprecated in sklearn >= 1.9)
    "svc_rbf": (CalibratedClassifierCV(SVC(), ensemble=False, cv=3),
                {"model__estimator__C": [0.5, 1.0, 2.0]}),
}
MANDATORY = ["dummy_most_frequent", "dummy_stratified", "logistic_regression"]


def make_pipeline(spec, keep_columns, num_cols, cat_cols, model_key) -> tuple[Pipeline, dict]:
    from sklearn.base import clone
    est, grid = MODEL_ZOO[model_key]
    pipe = Pipeline([
        ("features", FeatureBuilder(spec=spec, keep_columns=keep_columns)),
        ("preprocess", make_preprocessor(num_cols, cat_cols)),
        ("model", clone(est)),
    ])
    return pipe, grid
