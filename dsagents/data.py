"""Dataset loading, the one-time stratified split, and the locked test vault."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
              "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country", "income"]

DATASETS = {
    "titanic": {"file": "titanic.csv", "target": "Survived", "positive": "survived (1)"},
    "adult": {"file": "adult.csv", "target": "income", "positive": ">50K"},
}


def load(name: str) -> tuple[pd.DataFrame, pd.Series]:
    cfg = DATASETS[name]
    path = DATA_DIR / cfg["file"]
    if name == "titanic":
        df = pd.read_csv(path)
        y = df.pop("Survived").astype(int)
    elif name == "adult":
        df = pd.read_csv(path, header=None, names=ADULT_COLS, skipinitialspace=True,
                         na_values=["?"])
        lab = df.pop("income").astype(str).str.strip().str.rstrip(".")
        y = (lab == ">50K").astype(int)
    else:
        raise ValueError(name)
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "?": np.nan})
    return df, y.rename("target")


# Neutral name on purpose: the leak must be caught by the critic's statistical probes,
# not by an agent recognising the word "leak" in the column name.
LEAK_COL = "aux_score"


def inject_leak(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> pd.DataFrame:
    """Demo only: add a column that is a noisy copy of the label (a classic target proxy)."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    X[LEAK_COL] = y.values * 0.8 + rng.normal(0, 0.1, len(y))
    return X


class VaultError(RuntimeError):
    pass


@dataclass
class TestVault:
    """Holds the hold-out split. It can be opened exactly once, and only after a ``go`` verdict."""

    _X: pd.DataFrame
    _y: pd.Series
    access_log: list = field(default_factory=list)

    @property
    def n(self) -> int:  # size is not sensitive
        return len(self._y)

    @property
    def touched(self) -> bool:
        return len(self.access_log) > 0

    def release(self, verdict: str, requested_by: str) -> tuple[pd.DataFrame, pd.Series]:
        if verdict != "go":
            raise VaultError(f"Test split is locked: critic verdict is {verdict!r}.")
        if self.touched:
            raise VaultError("Test split was already released once; a second evaluation is not allowed.")
        self.access_log.append({"by": requested_by, "verdict": verdict})
        return self._X.copy(), self._y.copy()


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                              random_state=SEED)
    return (X_tr.reset_index(drop=True), y_tr.reset_index(drop=True),
            TestVault(X_te.reset_index(drop=True), y_te.reset_index(drop=True)))
