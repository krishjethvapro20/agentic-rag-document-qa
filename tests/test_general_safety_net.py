from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from agentic_rag import nodes


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GUARD_ENABLED", "false")
    monkeypatch.setenv("BASELINE_MODE", "false")
    monkeypatch.setenv("DIRECT_ROUTE", "true")
    monkeypatch.delenv("GENERAL_MAX_RERANK", raising=False)
    monkeypatch.setattr(nodes, "is_rerank_enabled", lambda: True, raising=False)


def _plan(monkeypatch, query, retrieved, route="general"):
    monkeypatch.setattr(
        nodes, "gateway_invoke",
        lambda **kw: SimpleNamespace(standalone_query=query, sub_queries=[query], route=route),
    )

    def fake_retrieve(*args, **kwargs):
        if isinstance(retrieved, Exception):
            raise retrieved
        return retrieved

    monkeypatch.setattr(nodes, "retrieve_parents", fake_retrieve)
    return nodes.planner_node({"messages": [HumanMessage(content=query)], "summary": ""})


def test_relevant_documents_force_the_docs_route(monkeypatch):
    out = _plan(monkeypatch, "Who developed Shor's algorithm?", [{"rerank_score": 7.4}])
    assert out["route"] == "docs"
    assert out["sub_queries"]


def test_irrelevant_documents_keep_the_general_route(monkeypatch):
    out = _plan(monkeypatch, "What is 9 times 7?", [{"rerank_score": -9.0}])
    assert out["route"] == "general"
    assert out["sub_queries"] == []


def test_empty_index_keeps_the_general_route(monkeypatch):
    out = _plan(monkeypatch, "What is 9 times 7?", [])
    assert out["route"] == "general"


def test_retrieval_error_falls_back_to_docs(monkeypatch):
    out = _plan(monkeypatch, "What is 9 times 7?", RuntimeError("index unavailable"))
    assert out["route"] == "docs"


def test_rerank_disabled_falls_back_to_docs(monkeypatch):
    monkeypatch.setattr(nodes, "is_rerank_enabled", lambda: False, raising=False)
    out = _plan(monkeypatch, "What is 9 times 7?", [{"rerank_score": -9.0}])
    assert out["route"] == "docs"


def test_threshold_is_configurable(monkeypatch):
    monkeypatch.setenv("GENERAL_MAX_RERANK", "-10")
    out = _plan(monkeypatch, "What is 9 times 7?", [{"rerank_score": -8.0}])
    assert out["route"] == "docs"


def test_threshold_boundary(monkeypatch):
    out_below = _plan(monkeypatch, "q", [{"rerank_score": -3.01}])
    assert out_below["route"] == "general"
    out_at = _plan(monkeypatch, "q", [{"rerank_score": -3.0}])
    assert out_at["route"] == "docs"


def test_history_route_never_runs_retrieval(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("retrieval must not run for the history route")

    monkeypatch.setattr(nodes, "gateway_invoke", lambda **kw: SimpleNamespace(
        standalone_query="q", sub_queries=["q"], route="history"))
    monkeypatch.setattr(nodes, "retrieve_parents", must_not_run)
    out = nodes.planner_node({"messages": [HumanMessage(content="What did I ask first?")], "summary": ""})
    assert out["route"] == "history"
