"""Offline Phase 3b reranker tests with a fake reranker (no real model load)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agentic_rag.stores as stores_mod
import agentic_rag.ingestion as ingestion_mod

from agentic_rag.stores import init_db, close_qdrant, get_qdrant_client
from agentic_rag.ingestion import index_document, retrieve_parents
from agentic_rag.hybrid import clear_bm25_cache


class _SameEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


class _FakeReranker:
    def __init__(self):
        self.calls = []

    def predict(self, pairs):
        pairs = list(pairs)
        self.calls.append(pairs)
        return [10.0 if "GOLD" in text else 0.0 for _query, text in pairs]


class _RaisingReranker:
    def predict(self, pairs):
        raise RuntimeError("fake reranker failure")


class TestRerankerPhase3b(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="rerank_retrieval_")
        self.environ_patch = patch.dict(
            os.environ,
            {
                "DATA_DIR": self.tmpdir,
                "HYBRID_ENABLED": "true",
                "VERSIONING_ENABLED": "true",
                "RERANK_ENABLED": "true",
            },
        )
        self.environ_patch.start()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        clear_bm25_cache()
        init_db()
        self.client = get_qdrant_client()
        self.embeddings_patch = patch.object(
            ingestion_mod, "get_embeddings", return_value=_SameEmbeddings()
        )
        self.embeddings_patch.start()

    def tearDown(self):
        self.embeddings_patch.stop()
        clear_bm25_cache()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        self.environ_patch.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _index(self, name, content):
        path = Path(self.tmpdir) / name
        path.write_text(content, encoding="utf-8")
        result = index_document(str(path))
        self.assertEqual(result["status"], "success", result)
        return result

    def _index_eight_with_gold(self):
        for i in range(7):
            self._index(
                f"guide{i}.txt",
                f"Office procedures handbook section {i} about office procedures and facilities.",
            )
        self._index("gold_note.txt", "GOLD special note about office picnic planning.")

    def test_a_rerank_puts_gold_first(self):
        self._index_eight_with_gold()
        fake = _FakeReranker()
        with patch("agentic_rag.reranker.get_reranker", return_value=fake):
            results = retrieve_parents("office procedures handbook", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["source"], "gold_note.txt")
        self.assertEqual(results[0]["rerank_score"], 10.0)

    def test_b_pool_larger_than_top_k(self):
        self._index_eight_with_gold()
        fake = _FakeReranker()
        with patch("agentic_rag.reranker.get_reranker", return_value=fake):
            retrieve_parents("office procedures handbook", top_k=3)
        self.assertEqual(len(fake.calls), 1)
        self.assertGreater(len(fake.calls[0]), 3)
        self.assertEqual(len(fake.calls[0]), 8)

    def test_c_rerank_disabled_never_calls_get_reranker(self):
        self._index("special_note.txt", "Special code ZX4471 appears here in this note.")
        fake = _FakeReranker()
        with patch.dict(os.environ, {"RERANK_ENABLED": "false"}):
            with patch("agentic_rag.reranker.get_reranker", return_value=fake) as mock_get:
                results = retrieve_parents("ZX4471", top_k=3)
        mock_get.assert_not_called()
        self.assertEqual(fake.calls, [])
        self.assertEqual(results[0]["source"], "special_note.txt")
        self.assertNotIn("rerank_score", results[0])

    def test_d_reranker_exception_falls_back(self):
        self._index("special_note.txt", "Special code ZX4471 appears here in this note.")
        with patch("agentic_rag.reranker.get_reranker", return_value=_RaisingReranker()):
            results = retrieve_parents("ZX4471", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["source"], "special_note.txt")
        self.assertNotIn("rerank_score", results[0])

    def test_e_status_filter_with_rerank(self):
        self._index("gold_policy_v1.txt", "GOLD code in the old policy text.")
        self._index("gold_policy_v2.txt", "Ordinary current policy text about facilities.")
        fake = _FakeReranker()
        with patch("agentic_rag.reranker.get_reranker", return_value=fake):
            default_results = retrieve_parents("GOLD policy", top_k=3)
            self.assertNotIn("gold_policy_v1.txt", [p["source"] for p in default_results])
            superseded_results = retrieve_parents("GOLD policy", top_k=3, include_superseded=True)
        self.assertIn("gold_policy_v1.txt", [p["source"] for p in superseded_results])
        self.assertEqual(superseded_results[0]["source"], "gold_policy_v1.txt")

    def test_f_dense_only_with_rerank(self):
        self._index_eight_with_gold()
        fake = _FakeReranker()
        with patch.dict(os.environ, {"HYBRID_ENABLED": "false"}):
            with patch("agentic_rag.reranker.get_reranker", return_value=fake):
                results = retrieve_parents("office procedures handbook", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["source"], "gold_note.txt")
        self.assertGreater(len(fake.calls[0]), 3)
