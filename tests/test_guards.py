"""Tests for the anti-reward-hacking guarantees. Run: pytest -q"""
import types

import numpy as np
import pandas as pd
import pytest

from dsagents import data as D
from dsagents.features import FeatureBuilder
from dsagents.llm import OfflineLLM, _extract_json
from dsagents.orchestrator import Run


def test_vault_locked_until_go():
    X, y = D.load("titanic")
    _, _, vault = D.split(X, y)
    for verdict in ("fix-first", "stop", None):
        with pytest.raises(D.VaultError):
            vault.release(verdict, "test")
    assert not vault.touched


def test_vault_single_use():
    X, y = D.load("titanic")
    _, _, vault = D.split(X, y)
    vault.release("go", "test")
    with pytest.raises(D.VaultError):
        vault.release("go", "test")


def test_split_is_stratified_and_disjoint():
    X, y = D.load("adult")
    X_tr, y_tr, vault = D.split(X, y)
    assert abs(y_tr.mean() - vault._y.mean()) < 0.005
    assert len(y_tr) + vault.n == len(y)


def test_title_vocabulary_learned_in_fit_only():
    train = pd.DataFrame({"Name": ["A, Mr. x"] * 12 + ["B, Mrs. y"] * 12})
    test = pd.DataFrame({"Name": ["C, Countess. z", "D, Mr. w"]})
    fb = FeatureBuilder([{"op": "title_from_text", "column": "Name", "name": "title"}], ["title"]).fit(train)
    assert fb.transform(test)["title"].tolist() == ["Rare", "Mr"]


def test_guard_rejects_unknown_op_and_blocked_column(tmp_path):
    run = Run("titanic", OfflineLLM(), tmp_path)
    run.t0 = 0
    out = {"features": [
        {"op": "target_encode", "column": "Sex", "name": "te"},          # not whitelisted
        {"op": "log1p", "column": "leak_score", "name": "x"},            # unknown/blocked
        {"op": "log1p", "column": "Fare", "name": "log_fare"},           # valid
    ]}
    fs = run.guard_features(out, ["Fare", "Sex", "leak_score"], {"Fare": "numeric", "Sex": "categorical"},
                            blocked={"leak_score"})
    assert [f["name"] for f in fs["spec"]] == ["log_fare"]


def test_critic_cannot_approve_a_leak(tmp_path):
    """Even if the critic LLM always says 'go', the leak must be blocked before the vault opens."""
    llm = OfflineLLM()
    llm._critic = lambda p: {"verdict": "go", "notes": "looks great"}
    m = Run("titanic", llm, tmp_path, inject_leak=True).execute()
    assert m["revisions"] >= 1
    final = __import__("json").loads((tmp_path / "titanic_leak_demo" / "05_features.json").read_text())
    assert "leak_score" not in final["enforced_spec"]["keep"]


def test_extract_json_tolerates_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_cohere_backend_parses_response(monkeypatch):
    import cohere
    from dsagents import llm as L

    class FakeClient:
        def __init__(self, api_key): pass
        def chat(self, **kw):
            assert kw["response_format"] == {"type": "json_object"}
            msg = types.SimpleNamespace(content=[types.SimpleNamespace(text='{"verdict": "go"}')])
            return types.SimpleNamespace(message=msg)

    monkeypatch.setenv("COHERE_API_KEY", "dummy")
    monkeypatch.setattr(cohere, "ClientV2", FakeClient)
    c = L.CohereLLM(min_interval_s=0)
    out, _ = c.chat_json("sys", "user", "critic", {})
    assert out == {"verdict": "go"}
