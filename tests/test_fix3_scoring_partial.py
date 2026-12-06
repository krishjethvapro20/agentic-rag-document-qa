"""Test for Fix 3: Explicit per-sub-query sufficiency, coverage metric, partial answers, and full refusal."""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from agentic_rag.state import BatchGradeOutput, BatchReframeOutput, SubQueryGrade, ReframedQuery
from agentic_rag.nodes import grader_node, router_edge, generate_node, reframe_node

BASE_DIR = Path(__file__).resolve().parent.parent


class TestScoringAndPartialAnswers(unittest.TestCase):
    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"

    def test_single_sub_query_pass(self):
        state = {
            "query": "What is Shor's algorithm?",
            "sub_queries": ["What is Shor's algorithm?"],
            "sub_query_results": [],
            "retry_count": 0,
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "What is Shor's algorithm?",
                    "attempt": 0,
                    "parents": [
                        {"parent_id": "p0", "source": "qc.pdf", "page": 1, "text": "Shor's algorithm factors integers."}
                    ],
                }
            ],
        }

        mock_grader_output = BatchGradeOutput(
            grades=[SubQueryGrade(sub_query_id="sq_0", relevant_chunk_ids=["p0"], sufficient=True, missing_info="None")]
        )

        def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
            if node_name == "grader_node":
                return mock_grader_output
            elif node_name == "generate_node":
                return AIMessage(content="Shor's algorithm factors large integers [qc.pdf, p.1].")
            raise ValueError(f"Unexpected node: {node_name}")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            grade_out = grader_node(state)

        self.assertAlmostEqual(grade_out["coverage"], 1.0)
        self.assertEqual(len(grade_out["sub_query_results"]), 1)
        self.assertTrue(grade_out["sub_query_results"][0]["sufficient"])

        state.update(grade_out)
        self.assertEqual(router_edge(state), "generate")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            gen_out = generate_node(state)

        ans = gen_out["messages"][0].content
        self.assertIn("Shor's algorithm", ans)
        self.assertNotIn("could not be found", ans.lower())
        self.assertFalse(gen_out.get("insufficient_context", False))

    def test_two_of_three_pass_partial_answer(self):
        # Simulate after retry: sq_0 and sq_1 passed on attempt 0; sq_2 reframed on attempt 1 and still failed
        state = {
            "query": "Compare A, B, and C",
            "sub_queries": [{"sub_query_id": "sq_2", "sub_query": "Details about C"}],
            "sub_query_results": [
                {"sub_query_id": "sq_0", "sub_query": "Details about A", "sufficient": True, "missing_info": "None"},
                {"sub_query_id": "sq_1", "sub_query": "Details about B", "sufficient": True, "missing_info": "None"},
                {"sub_query_id": "sq_2", "sub_query": "Details about C", "sufficient": False, "missing_info": "Missing C"},
            ],
            "retry_count": 1,
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "Details about A",
                    "attempt": 0,
                    "parents": [
                        {"parent_id": "pa", "source": "a.pdf", "page": 1, "text": "FACT_A: A is fast.", "is_relevant": True}
                    ],
                },
                {
                    "sub_query_id": "sq_1",
                    "sub_query": "Details about B",
                    "attempt": 0,
                    "parents": [
                        {"parent_id": "pb", "source": "b.pdf", "page": 2, "text": "FACT_B: B is reliable.", "is_relevant": True}
                    ],
                },
                {
                    "sub_query_id": "sq_2",
                    "sub_query": "Details about C",
                    "attempt": 1,
                    "parents": [
                        {"parent_id": "pc", "source": "c.pdf", "page": 3, "text": "IRRELEVANT_C: unrelated text."}
                    ],
                },
            ],
        }

        mock_grader_output = BatchGradeOutput(
            grades=[SubQueryGrade(sub_query_id="sq_2", relevant_chunk_ids=[], sufficient=False, missing_info="C missing")]
        )

        captured_prompts = []

        def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
            if node_name == "grader_node":
                return mock_grader_output
            elif node_name == "generate_node":
                captured_prompts.append(messages[1]["content"])
                return AIMessage(content="A is fast [a.pdf, p.1] and B is reliable [b.pdf, p.2].")
            raise ValueError(f"Unexpected node: {node_name}")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            grade_out = grader_node(state)

        self.assertAlmostEqual(grade_out["coverage"], 2 / 3, places=4)
        self.assertEqual(len(grade_out["sub_query_results"]), 3)
        state.update(grade_out)
        self.assertEqual(router_edge(state), "generate")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            gen_out = generate_node(state)

        # Only sufficient chunks (FACT_A, FACT_B) passed; IRRELEVANT_C excluded
        self.assertIn("FACT_A", captured_prompts[0])
        self.assertIn("FACT_B", captured_prompts[0])
        self.assertNotIn("IRRELEVANT_C", captured_prompts[0])

        ans = gen_out["messages"][0].content
        self.assertFalse(gen_out.get("insufficient_context", False))
        self.assertIn("Details about C", ans)
        self.assertIn("could not be found", ans.lower())

    def test_zero_pass_full_refusal(self):
        state = {
            "query": "What is the price of iPhone 16 Pro?",
            "sub_queries": ["price of iPhone 16 Pro"],
            "sub_query_results": [],
            "retry_count": 1,
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "price of iPhone 16 Pro",
                    "attempt": 1,
                    "parents": [
                        {"parent_id": "px", "source": "qc.pdf", "page": 1, "text": "Quantum bits."}
                    ],
                }
            ],
        }

        mock_grader_output = BatchGradeOutput(
            grades=[SubQueryGrade(sub_query_id="sq_0", relevant_chunk_ids=[], sufficient=False, missing_info="No price")]
        )

        def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
            if node_name == "grader_node":
                return mock_grader_output
            raise ValueError(f"Unexpected node: {node_name}")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            grade_out = grader_node(state)

        self.assertAlmostEqual(grade_out["coverage"], 0.0)
        state.update(grade_out)
        self.assertEqual(router_edge(state), "generate")

        gen_out = generate_node(state)

        self.assertTrue(gen_out["insufficient_context"])
        self.assertIn("could not find enough information", gen_out["messages"][0].content.lower())

    def test_coverage_naming_everywhere(self):
        for rel_path in ["agentic_rag/state.py", "agentic_rag/nodes.py", "agentic_rag/graph.py", "agentic_rag/app.py", "README.md"]:
            content = (BASE_DIR / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("0.70", content, f"{rel_path} still mentions 0.70 threshold")
            self.assertNotIn("evaluation_score", content, f"{rel_path} still uses evaluation_score instead of coverage")
            self.assertNotIn("relevance score", content.lower(), f"{rel_path} still says 'relevance score'")


if __name__ == "__main__":
    unittest.main()
