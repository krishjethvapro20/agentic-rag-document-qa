"""Test for Fix 2: Grader receives full parent chunk text and caps parent count instead of truncating."""

import os
import unittest
from unittest.mock import MagicMock, patch

from agentic_rag.state import BatchGradeOutput, SubQueryGrade
from agentic_rag.nodes import grader_node


class TestGraderFullText(unittest.TestCase):
    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"

    def test_grader_receives_full_parent_text(self):
        tail_fact = "SECRET_FACT_AT_END: Widget-X operates at 42 millikelvin."
        long_text = ("Filler background context. " * 90) + tail_fact
        self.assertGreater(len(long_text), 2000)

        state = {
            "query": "What temperature does Widget-X operate at?",
            "sub_queries": ["What temperature does Widget-X operate at?"],
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "What temperature does Widget-X operate at?",
                    "attempt": 0,
                    "parents": [
                        {
                            "parent_id": "p_1",
                            "source": "doc.pdf",
                            "page": 1,
                            "text": long_text,
                        }
                    ],
                }
            ],
        }

        captured_prompts = []
        mock_structured = MagicMock()

        def fake_invoke(messages):
            captured_prompts.append(messages[0].content)
            return BatchGradeOutput(
                grades=[
                    SubQueryGrade(
                        sub_query_id="sq_0",
                        relevant_chunk_ids=["p_1"],
                        sufficient=True,
                        missing_info="None",
                    )
                ]
            )

        mock_structured.invoke.side_effect = fake_invoke
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("agentic_rag.nodes.get_llm", return_value=mock_llm):
            grader_node(state)

        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        self.assertIn(tail_fact, prompt, "Grader prompt truncated the parent chunk text!")
        self.assertIn(long_text, prompt, "Grader prompt must include the full parent chunk text!")

    def test_grader_caps_parent_count_not_characters(self):
        # 6 large parent chunks of ~4500 chars each (~27k chars total)
        parents = []
        for i in range(6):
            marker = f"END_MARKER_{i}"
            text = (f"Chunk {i} body content. " * 200) + marker
            parents.append({
                "parent_id": f"p_{i}",
                "source": "large.pdf",
                "page": i + 1,
                "text": text,
            })

        state = {
            "query": "Large doc query",
            "sub_queries": ["Large doc query"],
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "Large doc query",
                    "attempt": 0,
                    "parents": parents,
                }
            ],
        }

        captured_prompts = []
        mock_structured = MagicMock()

        def fake_invoke(messages):
            captured_prompts.append(messages[0].content)
            return BatchGradeOutput(
                grades=[
                    SubQueryGrade(
                        sub_query_id="sq_0",
                        relevant_chunk_ids=["p_0"],
                        sufficient=True,
                        missing_info="None",
                    )
                ]
            )

        mock_structured.invoke.side_effect = fake_invoke
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("agentic_rag.nodes.get_llm", return_value=mock_llm):
            grader_node(state)

        prompt = captured_prompts[0]
        # Every parent that IS included must appear in FULL (never half-truncated)
        included_count = 0
        for p in parents:
            if p["parent_id"] in prompt:
                included_count += 1
                self.assertIn(p["text"], prompt, f"Included parent {p['parent_id']} was truncated!")

        self.assertGreaterEqual(included_count, 1)
        self.assertLess(included_count, len(parents), "Should cap number of parents when prompt is large")


if __name__ == "__main__":
    unittest.main()
