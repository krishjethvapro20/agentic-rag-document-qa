"""Test for Fix 4: Post-generation citation verification and .txt page metadata."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from agentic_rag.ingestion import load_document
from agentic_rag.nodes import generate_node, verify_citations


class TestCitationVerification(unittest.TestCase):
    def setUp(self):
        os.environ["BASELINE_MODE"] = "false"

    def test_txt_file_default_page_is_1(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = Path(tmpdir) / "sample_notes.txt"
            txt_path.write_text("Plain text policy document.", encoding="utf-8")
            docs = load_document(str(txt_path))
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["source"], "sample_notes.txt")
            self.assertEqual(docs[0].metadata["page"], 1)

    def test_valid_citation_kept_and_fake_citation_removed(self):
        state = {
            "query": "Explain Shor's algorithm and policy.",
            "summary": "",
            "sub_query_results": [
                {"sub_query_id": "sq_0", "sub_query": "Explain Shor's algorithm and policy.", "sufficient": True}
            ],
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "Explain Shor's algorithm and policy.",
                    "attempt": 0,
                    "parents": [
                        {
                            "parent_id": "p1",
                            "source": "quantum_computing.pdf",
                            "page": 2,
                            "text": "Shor's algorithm threatens RSA.",
                            "is_relevant": True,
                        },
                        {
                            "parent_id": "p2",
                            "source": "notes.txt",
                            "page": 1,
                            "text": "Internal security note.",
                            "is_relevant": True,
                        },
                    ],
                }
            ],
        }

        def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
            return AIMessage(
                content=(
                    "Shor's algorithm threatens RSA [quantum_computing.pdf, p.2]. "
                    "Security notes apply [notes.txt, p.1]. "
                    "Fake claim here [hallucinated_paper.pdf, p.9]. "
                    "Wrong page claim [quantum_computing.pdf, p.99]."
                )
            )

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            with self.assertLogs("agentic_rag.nodes", level="WARNING") as log_cm:
                out = generate_node(state)

        ans = out["messages"][0].content
        self.assertIn("[quantum_computing.pdf, p.2]", ans)
        self.assertIn("[notes.txt, p.1]", ans)
        self.assertNotIn("[hallucinated_paper.pdf, p.9]", ans)
        self.assertNotIn("[quantum_computing.pdf, p.99]", ans)
        # Verify warning was logged for invalid citations
        joined_logs = "\n".join(log_cm.output)
        self.assertIn("hallucinated_paper.pdf", joined_logs)
        self.assertIn("quantum_computing.pdf, p.99", joined_logs)

    def test_fullwidth_citation_normalized_to_standard(self):
        state = {
            "query": "Explain Shor's algorithm.",
            "summary": "",
            "sub_query_results": [
                {"sub_query_id": "sq_0", "sub_query": "Explain Shor's algorithm.", "sufficient": True}
            ],
            "retrieval_results": [
                {
                    "sub_query_id": "sq_0",
                    "sub_query": "Explain Shor's algorithm.",
                    "attempt": 0,
                    "parents": [
                        {
                            "parent_id": "p1",
                            "source": "quantum_computing.pdf",
                            "page": 1,
                            "text": "Shor's algorithm factors integers.",
                            "is_relevant": True,
                        }
                    ],
                }
            ],
        }

        def fake_gateway_invoke(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
            return AIMessage(content="Answer 【quantum_computing.pdf, p.1】.")

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway_invoke):
            out = generate_node(state)

        ans = out["messages"][0].content
        self.assertIn("[quantum_computing.pdf, p.1]", ans)
        self.assertNotIn("【", ans)
        self.assertNotIn("】", ans)

    def test_valid_spaced_citation_normalized(self):
        parents = [
            {
                "parent_id": "p1",
                "source": "machine_learning_systems.pdf",
                "page": 1,
                "text": "ML systems design.",
                "is_relevant": True,
            }
        ]
        ans = verify_citations("Result [ machine_learning_systems.pdf, p.1 ].", parents)
        self.assertIn("[machine_learning_systems.pdf, p.1]", ans)
        self.assertNotIn("[ machine_learning_systems.pdf, p.1 ]", ans)
        ans_fullwidth = verify_citations("Result 【 machine_learning_systems.pdf, p.1 】.", parents)
        self.assertIn("[machine_learning_systems.pdf, p.1]", ans_fullwidth)
        self.assertNotIn("【", ans_fullwidth)
        self.assertNotIn("】", ans_fullwidth)

    def test_fake_spaced_citation_removed(self):
        parents = [
            {
                "parent_id": "p1",
                "source": "machine_learning_systems.pdf",
                "page": 1,
                "text": "ML systems design.",
                "is_relevant": True,
            }
        ]
        ans = verify_citations("Result [ fake_paper.pdf, p.9 ].", parents)
        self.assertNotIn("[ fake_paper.pdf, p.9 ]", ans)
        self.assertNotIn("fake_paper", ans)
        ans_fullwidth = verify_citations("Result 【 fake_paper.pdf, p.9 】.", parents)
        self.assertNotIn("fake_paper", ans_fullwidth)

    def test_citation_with_version_normalized_to_canonical(self):
        """Parent has version 2, model writes [a.pdf, p.1] -> [a.pdf, v2, p.1]"""
        parents = [
            {
                "parent_id": "p1",
                "source": "a.pdf",
                "page": 1,
                "text": "Content v2.",
                "is_relevant": True,
                "version": 2,
            }
        ]
        ans = verify_citations("Answer [a.pdf, p.1].", parents)
        self.assertIn("[a.pdf, v2, p.1]", ans)
        self.assertNotIn("[a.pdf, p.1]", ans)

    def test_model_writes_wrong_version_normalized_to_real(self):
        """Model writes [a.pdf, v1, p.1] but parent is v2 -> [a.pdf, v2, p.1]"""
        parents = [
            {
                "parent_id": "p1",
                "source": "a.pdf",
                "page": 1,
                "text": "Content v2.",
                "is_relevant": True,
                "version": 2,
            }
        ]
        ans = verify_citations("Answer [a.pdf, v1, p.1].", parents)
        self.assertIn("[a.pdf, v2, p.1]", ans)
        self.assertNotIn("[a.pdf, v1, p.1]", ans)

    def test_parent_without_version_keeps_plain_form(self):
        """Parent without version metadata -> [a.pdf, p.1]"""
        parents = [
            {
                "parent_id": "p1",
                "source": "a.pdf",
                "page": 1,
                "text": "Content.",
                "is_relevant": True,
                # No version key
            }
        ]
        ans = verify_citations("Answer [a.pdf, p.1].", parents)
        self.assertIn("[a.pdf, p.1]", ans)
        self.assertNotIn("v1", ans)
        self.assertNotIn("v2", ans)

    def test_fake_citation_removed_both_forms(self):
        """Fake citation removed in both [file, p.X] and [file, vN, p.Y] forms"""
        parents = [
            {
                "parent_id": "p1",
                "source": "real.pdf",
                "page": 1,
                "text": "Real content.",
                "is_relevant": True,
                "version": 1,
            }
        ]
        # Fake citation in plain form
        ans = verify_citations("Answer [fake.pdf, p.5].", parents)
        self.assertNotIn("fake.pdf", ans)
        # Fake citation with version
        ans = verify_citations("Answer [fake.pdf, v3, p.5].", parents)
        self.assertNotIn("fake.pdf", ans)

    def test_fullwidth_with_version_normalized(self):
        """Fullwidth brackets with version also normalized"""
        parents = [
            {
                "parent_id": "p1",
                "source": "a.pdf",
                "page": 1,
                "text": "Content v2.",
                "is_relevant": True,
                "version": 2,
            }
        ]
        ans = verify_citations("Answer 【a.pdf, p.1】.", parents)
        self.assertIn("[a.pdf, v2, p.1]", ans)
        self.assertNotIn("【", ans)
        self.assertNotIn("】", ans)


if __name__ == "__main__":
    unittest.main()
