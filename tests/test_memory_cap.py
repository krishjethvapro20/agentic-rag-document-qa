from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from agentic_rag import memory


def _msgs(count, repeat=1100):
    out = []
    for i in range(count):
        text = f"M{i} " + "word " * repeat
        out.append(HumanMessage(content=text, id=str(i)) if i % 2 == 0 else AIMessage(content=text, id=str(i)))
    return out


def _fake_llm(monkeypatch):
    calls = []

    class FakeLLM:
        def invoke(self, prompt_messages):
            calls.append(1)
            return SimpleNamespace(content="short summary")

    monkeypatch.setattr("agentic_rag.llm_gateway.gateway_invoke", lambda messages, **kwargs: FakeLLM().invoke(messages))
    return calls


def _removed_ids(result):
    return {m.id for m in result.get("messages", []) if isinstance(m, RemoveMessage)}


def test_few_huge_messages_are_compressed(monkeypatch):
    calls = _fake_llm(monkeypatch)
    result = memory.summarize_check_node({"messages": _msgs(4), "summary": ""})
    assert result["summary"] == "short summary"
    assert _removed_ids(result) == {"0", "1", "2"}
    assert len(calls) == 1


def test_kept_part_shrinks_while_it_alone_is_over_the_limit(monkeypatch):
    _fake_llm(monkeypatch)
    result = memory.summarize_check_node({"messages": _msgs(8), "summary": ""})
    assert _removed_ids(result) == {"0", "1", "2", "3", "4", "5"}


def test_small_conversation_is_untouched(monkeypatch):
    calls = _fake_llm(monkeypatch)
    result = memory.summarize_check_node({"messages": _msgs(3, repeat=5), "summary": "old"})
    assert result == {"summary": "old"}
    assert calls == []


def test_single_huge_message_is_not_removed(monkeypatch):
    calls = _fake_llm(monkeypatch)
    result = memory.summarize_check_node({"messages": _msgs(1, repeat=4000), "summary": ""})
    assert result == {"summary": ""}
    assert calls == []
