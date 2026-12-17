from types import SimpleNamespace

from agentic_rag import graph as graph_mod
from agentic_rag import nodes


def test_stream_answer_returns_direct_answer(monkeypatch, tmp_path):
    monkeypatch.setenv("GUARD_ENABLED", "false")
    monkeypatch.setenv("BASELINE_MODE", "false")
    monkeypatch.setenv("DIRECT_ROUTE", "true")
    monkeypatch.setattr(nodes, "retrieve_parents", lambda *args, **kwargs: [])
    monkeypatch.setattr(nodes, "is_rerank_enabled", lambda: True, raising=False)
    monkeypatch.setattr(graph_mod, "get_memory_path", lambda: tmp_path / "mem.sqlite")
    monkeypatch.setattr(graph_mod, "_compiled_graph", None)
    monkeypatch.setattr(graph_mod, "_checkpoint_conn", None)
    monkeypatch.setattr(graph_mod, "_current_memory_path", None)
    monkeypatch.setattr(graph_mod, "is_embeddings_ready", lambda: True)
    monkeypatch.setattr(graph_mod, "log_query", lambda record: None)

    def fake(**kwargs):
        if kwargs.get("node_name") == "planner_node":
            q = "How many months are in a year?"
            return SimpleNamespace(standalone_query=q, sub_queries=[q], route="general")
        return SimpleNamespace(content="There are 12 months in a year.")

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    events = list(graph_mod._stream_answer_uncached("How many months are in a year?", "t-direct-1"))
    done = [e for e in events if e.get("type") == "done"][-1]
    assert done["final_answer"].startswith(nodes.GENERAL_LABEL)
    assert "12 months" in done["final_answer"]
    assert done["trace"]["route"] == "general"
    assert done["trace"]["sources_used"] == []
