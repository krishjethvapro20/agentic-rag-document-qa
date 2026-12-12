"""generate_node must redact PII from the final answer, and only when PII_REDACTION is on."""
import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from agentic_rag.state import BatchGradeOutput, SubQueryGrade
from agentic_rag.nodes import grader_node, generate_node

RAW_ANSWER = "Contact hr@example.com or call 555-123-4567 for leave questions [qc.pdf, p.1]."


def _state():
    return {
        "query": "Who do I contact about leave?",
        "sub_queries": ["Who do I contact about leave?"],
        "sub_query_results": [],
        "retry_count": 0,
        "retrieval_results": [
            {
                "sub_query_id": "sq_0",
                "sub_query": "Who do I contact about leave?",
                "attempt": 0,
                "parents": [
                    {"parent_id": "p0", "source": "qc.pdf", "page": 1, "text": "Leave questions go to HR."}
                ],
            }
        ],
    }


def _run_generate(answer_text):
    grade = BatchGradeOutput(
        grades=[SubQueryGrade(sub_query_id="sq_0", relevant_chunk_ids=["p0"], sufficient=True, missing_info="None")]
    )

    def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
        if node_name == "grader_node":
            return grade
        if node_name == "generate_node":
            return AIMessage(content=answer_text)
        raise ValueError(f"Unexpected node: {node_name}")

    state = _state()
    with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
        state.update(grader_node(state))
        out = generate_node(state)
    return out["messages"][0].content


class TestGenerateNodePII(unittest.TestCase):
    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"

    def test_pii_removed_when_enabled(self):
        with patch.dict(os.environ, {"PII_REDACTION": "true"}):
            text = _run_generate(RAW_ANSWER)
        self.assertNotIn("hr@example.com", text)
        self.assertNotIn("555-123-4567", text)
        self.assertIn("[email removed]", text)
        self.assertIn("[phone removed]", text)
        self.assertIn("[qc.pdf, p.1]", text)

    def test_pii_kept_when_disabled(self):
        with patch.dict(os.environ, {"PII_REDACTION": "false"}):
            text = _run_generate(RAW_ANSWER)
        self.assertIn("hr@example.com", text)
        self.assertIn("555-123-4567", text)

    def test_normal_answer_unchanged(self):
        normal = "Employees get 15 days of paid leave per year [qc.pdf, p.1]."
        with patch.dict(os.environ, {"PII_REDACTION": "true"}):
            text = _run_generate(normal)
        self.assertIn("15 days of paid leave", text)
        self.assertNotIn("removed]", text)


if __name__ == "__main__":
    unittest.main()
