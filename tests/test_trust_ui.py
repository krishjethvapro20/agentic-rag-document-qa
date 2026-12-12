from agentic_rag.app import format_trace_markdown

BASE = {"original_question": "q", "standalone_query": "q", "sub_queries": ["q"], "coverage": 1.0,
        "sub_query_results": [], "retry_count": 0, "sources_used": [], "llm_calls": 3, "insufficient_context": False}


def test_confidence_line_is_shown_when_the_trace_has_it():
    text = format_trace_markdown({**BASE, "trust": {"level": "high", "top_rerank": 5.3}})
    assert "Retrieval confidence:** `high` (top rerank score 5.3)" in text


def test_confidence_line_is_absent_without_trust_or_when_unknown():
    assert "Retrieval confidence" not in format_trace_markdown(BASE)
    assert "Retrieval confidence" not in format_trace_markdown({**BASE, "trust": {}})
    assert "Retrieval confidence" not in format_trace_markdown({**BASE, "trust": {"level": "unknown", "top_rerank": None}})
