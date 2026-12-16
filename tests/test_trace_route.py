from agentic_rag.app import format_trace_markdown


def test_direct_route_shows_route_line_and_no_coverage():
    md = format_trace_markdown({"route": "general", "llm_calls": 1, "sources_used": [], "sub_queries": []})
    assert "Route:" in md
    assert "no documents searched" in md
    assert "Coverage" not in md


def test_docs_route_trace_is_unchanged():
    md = format_trace_markdown({
        "route": "docs", "llm_calls": 3, "coverage": 1.0, "sources_used": ["a.txt (p.1)"],
        "sub_queries": ["q"], "sub_query_results": [{"sufficient": True}],
    })
    assert "Route:" not in md
    assert "Coverage" in md
