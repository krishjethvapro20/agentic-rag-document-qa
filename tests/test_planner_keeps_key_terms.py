from unittest.mock import patch

from langchain_core.messages import HumanMessage

import agentic_rag.nodes as nodes
from agentic_rag.state import PlannerOutput


def test_planner_prompt_tells_the_model_to_keep_key_terms():
    captured = {}

    def fake_invoke(**kwargs):
        captured["messages"] = kwargs["messages"]
        return PlannerOutput(standalone_query="q", sub_queries=["q"])

    question = "On international flights longer than how many hours is premium economy allowed?"
    with patch.object(nodes, "gateway_invoke", side_effect=fake_invoke), \
         patch.object(nodes, "is_extraction_attempt", return_value=False), \
         patch.object(nodes, "is_semantic_extraction_attempt", return_value=False):
        nodes.planner_node({"messages": [HumanMessage(content=question)], "summary": ""})
    prompt = captured["messages"][0]["content"]
    assert "Keep the exact key terms, numbers and units" in prompt
    assert "Never turn a question that asks for a threshold" in prompt
    assert question in prompt
