from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agentic_rag import nodes


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("GUARD_ENABLED", "false")
    monkeypatch.setenv("BASELINE_MODE", "false")
    monkeypatch.delenv("DIRECT_ROUTE", raising=False)
    monkeypatch.delenv("GENERAL_MAX_RERANK", raising=False)
    # the safety net runs a real retrieval for general routes; keep the unit tests offline
    monkeypatch.setattr(nodes, "retrieve_parents", lambda *args, **kwargs: [])
    monkeypatch.setattr(nodes, "is_rerank_enabled", lambda: True, raising=False)


def _plan(monkeypatch, query, route, flag=True):
    if flag:
        monkeypatch.setenv("DIRECT_ROUTE", "true")

    def fake(**kwargs):
        return SimpleNamespace(standalone_query=query, sub_queries=[query], route=route)

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    state = {"messages": [HumanMessage(content=query)], "summary": ""}
    return nodes.planner_node(state)


def test_flag_on_general_skips_retrieval(monkeypatch):
    out = _plan(monkeypatch, "How many months are in a year?", "general")
    assert out["route"] == "general"
    assert out["sub_queries"] == []
    assert out["guard_refusal"] is False


def test_flag_on_history_skips_retrieval(monkeypatch):
    out = _plan(monkeypatch, "What did I ask you first in this chat?", "history")
    assert out["route"] == "history"
    assert out["sub_queries"] == []


def test_flag_off_always_docs(monkeypatch):
    out = _plan(monkeypatch, "How many months are in a year?", "general", flag=False)
    assert out["route"] == "docs"
    assert out["sub_queries"] == ["How many months are in a year?"]


def test_docs_route_resets_state(monkeypatch):
    out = _plan(monkeypatch, "How many sick days do employees get?", "docs")
    assert out["route"] == "docs"
    assert out["sub_queries"]


def test_unknown_route_falls_back_to_docs(monkeypatch):
    out = _plan(monkeypatch, "How many months are in a year?", "weather")
    assert out["route"] == "docs"


def test_docs_only_wording_forces_docs(monkeypatch):
    out = _plan(monkeypatch, "Using only my uploaded documents, how many months are in a year?", "general")
    assert out["route"] == "docs"
    assert out["sub_queries"]


def test_hinglish_docs_only_forces_docs(monkeypatch):
    out = _plan(monkeypatch, "Sirf documents se batao, ek saal me kitne months hote hain?", "general")
    assert out["route"] == "docs"


def test_historical_query_forces_docs(monkeypatch):
    out = _plan(monkeypatch, "What was the original leave policy?", "general")
    assert out["route"] == "docs"
    assert out["include_superseded"] is True


@pytest.mark.parametrize("q", [
    "Answer only from the documents",
    "Using only my uploaded documents, what is the limit?",
    "According to the documents, what is the limit?",
    "Answer from my uploaded files please",
    "Based on the uploaded PDF, who wrote it?",
    "Sirf uploaded documents se batao",
    "documents se hi batao",
])
def test_wants_docs_only_true(q):
    assert nodes.wants_docs_only(q) is True


@pytest.mark.parametrize("q", [
    "How many months are in a year?",
    "What is a PDF?",
    "Who developed Shor's algorithm?",
    "What is the capital of France?",
])
def test_wants_docs_only_false(q):
    assert nodes.wants_docs_only(q) is False


def test_planner_route_key():
    assert nodes.planner_route_key({"guard_refusal": True, "route": "general"}) == "guard_end"
    assert nodes.planner_route_key({"route": "general"}) == "direct"
    assert nodes.planner_route_key({"route": "history"}) == "direct"
    assert nodes.planner_route_key({"route": "docs"}) is None
    assert nodes.planner_route_key({}) is None


def _direct_state(route, query, prior=None):
    msgs = list(prior or []) + [HumanMessage(content=query)]
    return {"messages": msgs, "summary": "", "query": query, "route": route}


def test_general_answer_is_labelled(monkeypatch):
    captured = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content="There are 12 months in a year.")

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    out = nodes.answer_direct_node(_direct_state("general", "How many months are in a year?"))
    text = out["messages"][-1].content
    assert text.startswith(nodes.GENERAL_LABEL)
    assert "12 months" in text
    assert out["sources_used"] == []
    assert out["insufficient_context"] is False
    assert captured["node_name"] == "answer_direct_node"


def test_history_answer_uses_earlier_messages_and_no_label(monkeypatch):
    captured = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content="You first asked about paid sick leave.")

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    prior = [
        HumanMessage(content="How many days of paid sick leave do employees get per year?"),
        AIMessage(content="14 days."),
    ]
    out = nodes.answer_direct_node(_direct_state("history", "What did I ask you first in this chat?", prior))
    text = out["messages"][-1].content
    assert not text.startswith(nodes.GENERAL_LABEL)
    prompt = " ".join(m["content"] for m in captured["messages"])
    assert "paid sick leave" in prompt


def test_history_prompt_is_capped_and_keeps_newest(monkeypatch):
    captured = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content="ok")

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    prior = []
    for i in range(40):
        text = f"MARKER_{i} " + "word " * 1000
        prior.append(HumanMessage(content=text) if i % 2 == 0 else AIMessage(content=text))
    nodes.answer_direct_node(_direct_state("history", "What did I ask first?", prior))
    prompt = " ".join(m["content"] for m in captured["messages"])
    assert "MARKER_39" in prompt
    assert "MARKER_0 " not in prompt
    assert len(prompt) < 16000


def test_direct_answer_pii_is_masked(monkeypatch):
    monkeypatch.setattr(nodes, "is_pii_redaction_enabled", lambda: True)
    monkeypatch.setattr(nodes, "gateway_invoke", lambda **kw: SimpleNamespace(content="Call +91 98765 43210 now."))
    out = nodes.answer_direct_node(_direct_state("general", "Who should I call?"))
    assert "98765" not in out["messages"][-1].content


def test_direct_answer_llm_failure_does_not_crash(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("llm down")

    monkeypatch.setattr(nodes, "gateway_invoke", boom)
    out = nodes.answer_direct_node(_direct_state("general", "How many months are in a year?"))
    text = out["messages"][-1].content
    assert text and not text.startswith(nodes.GENERAL_LABEL)
