"""Offline Phase 3a hybrid retrieval tests: RRF, BM25 over Qdrant payloads, status filter, cache invalidation."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client.http import models

import agentic_rag.stores as stores_mod
import agentic_rag.ingestion as ingestion_mod

from agentic_rag.stores import (
    init_db,
    close_qdrant,
    get_qdrant_client,
    get_parents_by_ids,
    mark_doc_status,
    sync_qdrant_doc_payload_for_doc,
    QDRANT_COLLECTION_NAME,
)
from agentic_rag.ingestion import index_document, retrieve_parents
from agentic_rag.hybrid import clear_bm25_cache, reciprocal_rank_fusion, tokenize


class _SameEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


class TestHybridRetrievalPhase3a(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="hybrid_retrieval_")
        self.environ_patch = patch.dict(
            os.environ,
            {"DATA_DIR": self.tmpdir, "HYBRID_ENABLED": "true", "VERSIONING_ENABLED": "true", "RERANK_ENABLED": "false"},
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

    def test_a_rrf_fixed_rank_lists(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]], k=60)
        self.assertEqual([cid for cid, _ in fused], ["c", "b", "a", "d"])
        scores = dict(fused)
        self.assertAlmostEqual(scores["b"], 1 / 62 + 1 / 62, places=12)
        self.assertAlmostEqual(scores["c"], 1 / 63 + 1 / 61, places=12)
        self.assertAlmostEqual(scores["a"], 1 / 61, places=12)
        self.assertAlmostEqual(scores["d"], 1 / 63, places=12)
        self.assertEqual(tokenize("ZX-4471 costs $75 v2"), ["zx", "4471", "costs", "75", "v2"])

    def test_b_unique_token_doc_in_results(self):
        for i in range(7):
            self._index(f"guide{i}.txt", f"Ordinary handbook section {i} about office facilities and general procedures.")
        self._index("special_note.txt", "Special code ZX4471 appears here in this note.")
        results = retrieve_parents("ZX4471", top_k=3)
        sources = [p["source"] for p in results]
        self.assertIn("special_note.txt", sources)
        match = next(p for p in results if p["source"] == "special_note.txt")
        self.assertIn("ZX4471", match["text"])

    def test_c_status_filter_superseded_token(self):
        self._index("token_policy_v1.txt", "Code ZX4471 in the old policy text.")
        self._index("token_policy_v2.txt", "Ordinary current policy text about facilities.")
        default_results = retrieve_parents("ZX4471", top_k=3)
        self.assertNotIn("token_policy_v1.txt", [p["source"] for p in default_results])
        superseded_results = retrieve_parents("ZX4471", top_k=3, include_superseded=True)
        self.assertIn("token_policy_v1.txt", [p["source"] for p in superseded_results])

    def test_d_cache_invalidation(self):
        for i in range(3):
            self._index(f"base{i}.txt", f"Ordinary base section {i} about office procedures and facilities.")
        first = retrieve_parents("QW9876", top_k=3)
        self.assertNotIn("late_note.txt", [p["source"] for p in first])

        late = self._index("late_note.txt", "Late arriving code QW9876 is documented here.")
        second = retrieve_parents("QW9876", top_k=3)
        self.assertIn("late_note.txt", [p["source"] for p in second])

        mark_doc_status(late["doc_id"], "superseded")
        sync_qdrant_doc_payload_for_doc(self.client, late["doc_id"])
        third = retrieve_parents("QW9876", top_k=3)
        self.assertNotIn("late_note.txt", [p["source"] for p in third])

    def test_e_hybrid_disabled_returns_dense_only(self):
        for i in range(7):
            self._index(f"guide{i}.txt", f"Ordinary handbook section {i} about office facilities and general procedures.")
        self._index("special_note.txt", "Special code ZX4471 appears here in this note.")

        with patch.dict(os.environ, {"HYBRID_ENABLED": "false"}):
            results = retrieve_parents("ZX4471", top_k=3)

        query_filter = models.Filter(
            must=[models.FieldCondition(key="status", match=models.MatchValue(value="current"))]
        )
        dense_points = self.client.query_points(
            collection_name=QDRANT_COLLECTION_NAME,
            query=[0.1] * 384,
            limit=3,
            with_payload=True,
            query_filter=query_filter,
        ).points
        expected_parent_ids = []
        seen = set()
        for pt in dense_points:
            pid = pt.payload["parent_id"]
            if pid not in seen:
                seen.add(pid)
                expected_parent_ids.append(pid)
        expected_ids = [p["parent_id"] for p in get_parents_by_ids(expected_parent_ids)]
        self.assertEqual([p["parent_id"] for p in results], expected_ids)
