"""Offline unit tests for Step 2: SQLite documents table, idempotent migration,
Qdrant payload sync/repair, status helpers, and delete_document with promotion.

Uses a temp DATA_DIR and real local Qdrant (no embeddings needed; points are
upserted with dummy 384-d vectors). No network, no real LLM calls.
"""

import os
import shutil
import tempfile
import uuid
import unittest
from unittest.mock import patch, MagicMock

from qdrant_client.http import models

from pathlib import Path

import agentic_rag.stores as stores_mod
import agentic_rag.ingestion as ingestion_mod

from agentic_rag.stores import (
    init_db,
    migrate_version_metadata,
    ensure_versioning_ready,
    sync_qdrant_doc_payload,
    store_document_metadata,
    get_max_version_for_family,
    get_doc_by_family_version,
    get_docs_by_family,
    mark_family_superseded,
    mark_doc_status,
    delete_document,
    get_indexed_docs,
    close_qdrant,
    get_qdrant_client,
    QDRANT_COLLECTION_NAME,
    get_sqlite_conn,
)
from agentic_rag.ingestion import index_document, retrieve_parents
from agentic_rag.config import get_sqlite_path, get_data_dir


class TestVersionStep2Stores(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="step2_stores_")
        self.environ_patch = patch.dict(os.environ, {"DATA_DIR": self.tmpdir})
        self.environ_patch.start()
        close_qdrant()
        # Reset versioning-ready state so each test starts fresh
        stores_mod._versioning_ready_dir = None
        init_db()
        self.client = get_qdrant_client()

    def tearDown(self):
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        self.environ_patch.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _upsert_point(self, doc_id, source, doc_family=None, version=None, status=None):
        point_id = str(uuid.uuid4())
        payload = {
            "child_id": str(uuid.uuid4()),
            "parent_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "source": source,
            "page": 1,
            "text": "sample text",
        }
        if doc_family is not None:
            payload["doc_family"] = doc_family
        if version is not None:
            payload["version"] = version
        if status is not None:
            payload["status"] = status
        self.client.upsert(
            collection_name=QDRANT_COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=[0.0] * 384,
                    payload=payload,
                )
            ],
            wait=True,
        )
        return point_id

    def _store_parent(self, doc_id, source, parent_id="p1", page=1, text="text"):
        from agentic_rag.stores import store_parents
        store_parents([
            {
                "parent_id": parent_id,
                "doc_id": doc_id,
                "source": source,
                "page": page,
                "text": text,
            }
        ])

    def test_init_creates_documents_table(self):
        import sqlite3
        from agentic_rag.stores import get_sqlite_conn
        with get_sqlite_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
            )
            self.assertIsNotNone(cur.fetchone())
            cur.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='documents'"
            )
            sql = cur.fetchone()[0]
            self.assertIn("UNIQUE(doc_family, version)", sql)

    def test_migrate_backfills_parents_as_v1_current(self):
        # Insert a parent with doc_id not in documents (simulating legacy data)
        doc_id = "legacy_skybasket_hash"
        self._store_parent(doc_id, "skybasket_handbook.pdf", parent_id="p_legacy")

        migrate_version_metadata(client=self.client)

        doc = get_doc_by_family_version("skybasket_handbook", 1)
        self.assertIsNotNone(doc)
        self.assertEqual(doc["doc_id"], doc_id)
        self.assertEqual(doc["source"], "skybasket_handbook.pdf")
        self.assertEqual(doc["doc_family"], "skybasket_handbook")
        self.assertEqual(doc["version"], 1)
        self.assertEqual(doc["status"], "current")

    def test_migrate_is_idempotent(self):
        doc_id = "legacy_skybasket_hash"
        self._store_parent(doc_id, "skybasket_handbook.pdf", parent_id="p_legacy")

        migrate_version_metadata(client=self.client)
        migrate_version_metadata(client=self.client)
        migrate_version_metadata(client=self.client)

        # Should still be exactly one document row
        docs = get_docs_by_family("skybasket_handbook")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["version"], 1)
        self.assertEqual(docs[0]["status"], "current")

    def test_sync_qdrant_payload_repairs_missing_fields(self):
        doc_id = "doc_sync_test"
        # Store metadata in SQLite first
        store_document_metadata(doc_id, "handbook_v2.pdf", "handbook", 2, None, "current")
        # Upsert Qdrant point WITHOUT doc_family/version/status (mismatched/missing)
        self._upsert_point(doc_id, "handbook_v2.pdf")

        sync_qdrant_doc_payload(client=self.client)

        # Scroll back and verify payload was repaired
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        found = False
        for pt in points:
            if pt.payload and pt.payload.get("doc_id") == doc_id:
                found = True
                self.assertEqual(pt.payload["doc_family"], "handbook")
                self.assertEqual(pt.payload["version"], 2)
                self.assertEqual(pt.payload["status"], "current")
        self.assertTrue(found, f"Point for {doc_id} not found in Qdrant after sync")

    def test_store_and_get_metadata(self):
        store_document_metadata("doc_a", "leave_policy_v1.txt", "leave_policy", 1, None, "current")
        store_document_metadata("doc_b", "leave_policy_v2.txt", "leave_policy", 2, None, "current")

        self.assertEqual(get_max_version_for_family("leave_policy"), 2)
        doc = get_doc_by_family_version("leave_policy", 1)
        self.assertEqual(doc["doc_id"], "doc_a")
        self.assertEqual(doc["status"], "current")

    def test_mark_family_superseded(self):
        store_document_metadata("doc_a", "leave_policy_v1.txt", "leave_policy", 1, None, "current")
        store_document_metadata("doc_b", "leave_policy_v2.txt", "leave_policy", 2, None, "current")

        mark_family_superseded("leave_policy")

        docs = get_docs_by_family("leave_policy")
        for d in docs:
            self.assertEqual(d["status"], "superseded")

    def test_mark_doc_status(self):
        store_document_metadata("doc_a", "leave_policy_v1.txt", "leave_policy", 1, None, "current")
        mark_doc_status("doc_a", "superseded")
        doc = get_doc_by_family_version("leave_policy", 1)
        self.assertEqual(doc["status"], "superseded")

    def test_delete_document_promotes_highest_remaining(self):
        # v1 is superseded, v2 is current (realistic state after v2 upload)
        store_document_metadata("doc_v1", "leave_policy_v1.txt", "leave_policy", 1, None, "superseded")
        store_document_metadata("doc_v2", "leave_policy_v2.txt", "leave_policy", 2, None, "current")
        self._store_parent("doc_v1", "leave_policy_v1.txt", parent_id="p_v1")
        self._store_parent("doc_v2", "leave_policy_v2.txt", parent_id="p_v2")
        self._upsert_point("doc_v1", "leave_policy_v1.txt", "leave_policy", 1, "superseded")
        self._upsert_point("doc_v2", "leave_policy_v2.txt", "leave_policy", 2, "current")

        # Delete v2 (current) -> v1 should be promoted to current
        result = delete_document("doc_v2")
        self.assertEqual(result["status"], "deleted")
        self.assertIsNotNone(result["promoted"])
        self.assertEqual(result["promoted"]["doc_id"], "doc_v1")

        doc_v1 = get_doc_by_family_version("leave_policy", 1)
        self.assertEqual(doc_v1["status"], "current")

        # v2 should be gone
        doc_v2 = get_doc_by_family_version("leave_policy", 2)
        self.assertIsNone(doc_v2)

    def test_delete_document_when_no_remaining(self):
        store_document_metadata("doc_v1", "leave_policy_v1.txt", "leave_policy", 1, None, "current")
        self._store_parent("doc_v1", "leave_policy_v1.txt", parent_id="p_v1")
        self._upsert_point("doc_v1", "leave_policy_v1.txt", "leave_policy", 1, "current")

        result = delete_document("doc_v1")
        self.assertEqual(result["status"], "deleted")
        self.assertIsNone(result["promoted"])
        self.assertIsNone(get_doc_by_family_version("leave_policy", 1))

    def test_delete_document_not_found(self):
        result = delete_document("nonexistent_doc_id")
        self.assertEqual(result["status"], "not_found")

    def test_get_indexed_docs_includes_version_status(self):
        store_document_metadata("doc_a", "leave_policy_v1.txt", "leave_policy", 1, None, "current")
        store_document_metadata("doc_b", "leave_policy_v2.txt", "leave_policy", 2, None, "superseded")
        self._store_parent("doc_a", "leave_policy_v1.txt", parent_id="p_a")
        self._store_parent("doc_b", "leave_policy_v2.txt", parent_id="p_b")

        docs = get_indexed_docs()
        families = {d["doc_family"] for d in docs}
        self.assertIn("leave_policy", families)
        leave_docs = [d for d in docs if d["doc_family"] == "leave_policy"]
        versions = {d["version"]: d["status"] for d in leave_docs}
        self.assertEqual(versions[1], "current")
        self.assertEqual(versions[2], "superseded")

    def test_startup_path_repairs_legacy_parents_only_rows(self):
        # Simulate legacy data: rows only in parents, missing from documents table
        doc_id = "legacy_hash_only_parents"
        self._store_parent(doc_id, "legacy_handbook.pdf", parent_id="p_legacy")

        # Run the startup path: init_db + migrate_version_metadata
        init_db()
        migrate_version_metadata(client=self.client)

        # The legacy parent row should now appear in get_indexed_docs()
        docs = get_indexed_docs()
        found = [d for d in docs if d["doc_id"] == doc_id]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["version"], 1)
        self.assertEqual(found[0]["status"], "current")
        self.assertEqual(found[0]["parent_count"], 1)

    def test_sync_qdrant_payload_paginates_all_points(self):
        # Store metadata for 5 docs in SQLite
        for i in range(1, 6):
            store_document_metadata(f"doc_{i}", f"policy_v{i}.txt", "policy", i, None, "current")

        # Upsert 5 Qdrant points WITHOUT doc_family/version/status
        for i in range(1, 6):
            self._upsert_point(f"doc_{i}", f"policy_v{i}.txt")

        # Sync with page_size=2 (should require 3 pages)
        sync_qdrant_doc_payload(client=self.client, page_size=2)

        # Verify all 5 points were repaired
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        repaired_count = 0
        for pt in points:
            if pt.payload and pt.payload.get("doc_id", "").startswith("doc_"):
                repaired_count += 1
                self.assertEqual(pt.payload["doc_family"], "policy")
                self.assertEqual(pt.payload["version"], int(pt.payload["doc_id"].split("_")[1]))
                self.assertEqual(pt.payload["status"], "current")
        self.assertEqual(repaired_count, 5, "All 5 points should be repaired despite pagination")

    def test_sync_qdrant_pagination_scroll_called_at_least_3_times(self):
        # Store metadata for 5 docs in SQLite
        for i in range(1, 6):
            store_document_metadata(f"doc_p_{i}", f"policy_v{i}.txt", "policy", i, None, "current")

        # Upsert 5 Qdrant points WITHOUT doc_family/version/status
        for i in range(1, 6):
            self._upsert_point(f"doc_p_{i}", f"policy_v{i}.txt")

        # Wrap client.scroll with wraps= to count real calls
        with unittest.mock.patch.object(
            self.client, "scroll", wraps=self.client.scroll
        ) as mock_scroll:
            sync_qdrant_doc_payload(client=self.client, page_size=2)
            # 5 points with page_size=2 => pages of 2, 2, 1 => at least 3 scroll calls
            self.assertGreaterEqual(
                mock_scroll.call_count, 3,
                f"Expected scroll called >= 3 times (5 points, page_size=2), got {mock_scroll.call_count}"
            )

    def test_migrate_repairs_wrong_status_in_qdrant(self):
        # SQLite says "current", but Qdrant point has wrong status "superseded"
        doc_id = "doc_wrong_status"
        store_document_metadata(doc_id, "policy_v2.txt", "policy", 2, None, "current")
        self._store_parent(doc_id, "policy_v2.txt", parent_id="p_wrong")
        
        # Upsert Qdrant point with WRONG status (superseded instead of current)
        self._upsert_point(doc_id, "policy_v2.txt", "policy", 2, "superseded")

        # Run migration - should repair the wrong status
        migrate_version_metadata(client=self.client)

        # Verify Qdrant payload was corrected to "current"
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        for pt in points:
            if pt.payload and pt.payload.get("doc_id") == doc_id:
                self.assertEqual(pt.payload["status"], "current", 
                    "Wrong status 'superseded' in Qdrant should be repaired to 'current'")
                self.assertEqual(pt.payload["version"], 2)
                self.assertEqual(pt.payload["doc_family"], "policy")
                return
        self.fail("Point not found in Qdrant after migration")

    def test_ensure_versioning_ready_runs_migrate_once(self):
        call_count = {"n": 0}

        def fake_migrate(client=None):
            call_count["n"] += 1

        with unittest.mock.patch.object(
            stores_mod, "migrate_version_metadata", side_effect=fake_migrate
        ):
            ensure_versioning_ready()
            ensure_versioning_ready()
            ensure_versioning_ready()

        self.assertEqual(call_count["n"], 1, "migrate_version_metadata should run once per DATA_DIR")

    def test_ensure_versioning_ready_repairs_legacy_parents_only_rows(self):
        # Simulate legacy data: rows only in parents, missing from documents table
        doc_id = "legacy_hash_only_parents"
        self._store_parent(doc_id, "legacy_handbook.pdf", parent_id="p_legacy")

        ensure_versioning_ready()

        docs = get_indexed_docs()
        found = [d for d in docs if d["doc_id"] == doc_id]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["version"], 1)
        self.assertEqual(found[0]["status"], "current")
        self.assertEqual(found[0]["parent_count"], 1)

    def test_ensure_versioning_ready_runs_again_after_data_dir_change(self):
        call_count = {"n": 0}

        def fake_migrate(client=None):
            call_count["n"] += 1

        with unittest.mock.patch.object(
            stores_mod, "migrate_version_metadata", side_effect=fake_migrate
        ):
            ensure_versioning_ready()
            self.assertEqual(call_count["n"], 1)

            # Change DATA_DIR to a second temp dir
            second_tmp = tempfile.mkdtemp(prefix="step2_stores_second_")
            try:
                with patch.dict(os.environ, {"DATA_DIR": second_tmp}):
                    ensure_versioning_ready()
                    self.assertEqual(call_count["n"], 2, "migrate should run again for new DATA_DIR")
            finally:
                shutil.rmtree(second_tmp, ignore_errors=True)


class _MockEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 384


class TestVersionStep4Ingestion(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="step4_ingestion_")
        self.environ_patch = patch.dict(os.environ, {"DATA_DIR": self.tmpdir})
        self.environ_patch.start()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        init_db()
        self.client = get_qdrant_client()
        self.embeddings_patch = patch.object(
            ingestion_mod, "get_embeddings", return_value=_MockEmbeddings()
        )
        self.embeddings_patch.start()

    def tearDown(self):
        self.embeddings_patch.stop()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        self.environ_patch.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_txt(self, name, content):
        path = Path(self.tmpdir) / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def test_v1_then_v2_supersedes_v1(self):
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
        v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")
        self.assertEqual(r1["version"], 1)
        self.assertEqual(r1["doc_family"], "leave_policy")

        r2 = index_document(v2_path)
        self.assertEqual(r2["status"], "success")
        self.assertEqual(r2["doc_status"], "current")
        self.assertEqual(r2["version"], 2)
        self.assertEqual(r2["doc_family"], "leave_policy")

        # v1 should be superseded in SQLite
        doc_v1 = get_doc_by_family_version("leave_policy", 1)
        self.assertIsNotNone(doc_v1)
        self.assertEqual(doc_v1["status"], "superseded")

        # v2 should be current in SQLite
        doc_v2 = get_doc_by_family_version("leave_policy", 2)
        self.assertIsNotNone(doc_v2)
        self.assertEqual(doc_v2["status"], "current")

        # Qdrant payloads should match - must find at least one point per version
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=20,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        found_v1 = False
        found_v2 = False
        for pt in points:
            p = pt.payload or {}
            if p.get("doc_family") == "leave_policy":
                if p.get("version") == 1:
                    found_v1 = True
                    self.assertEqual(p["status"], "superseded")
                elif p.get("version") == 2:
                    found_v2 = True
                    self.assertEqual(p["status"], "current")
        self.assertTrue(found_v1, "No Qdrant point found for leave_policy v1")
        self.assertTrue(found_v2, "No Qdrant point found for leave_policy v2")

    def test_duplicate_family_version_different_content_rejected(self):
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")

        # Same family+version, different content -> rejected
        v1_alt_path = self._write_txt("leave_policy_v1.txt", "Employees get 99 days of leave.")
        r2 = index_document(v1_alt_path)
        self.assertEqual(r2["status"], "rejected")
        self.assertIn("error", r2)

        # Nothing new indexed: only v1 should exist
        docs = get_docs_by_family("leave_policy")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["version"], 1)

    def test_date_only_filenames_do_not_supersede(self):
        r1_path = self._write_txt("report_2025-01-01.txt", "Report for 2025.")
        r2_path = self._write_txt("report_2026-01-01.txt", "Report for 2026.")

        r1 = index_document(r1_path)
        r2 = index_document(r2_path)

        # Both should be current (different doc_families because date stays in family)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")
        self.assertEqual(r2["status"], "success")
        self.assertEqual(r2["doc_status"], "current")

        # Different families
        self.assertNotEqual(r1["doc_family"], r2["doc_family"])

        docs = get_indexed_docs()
        report_docs = [d for d in docs if "report" in d["doc_family"]]
        self.assertEqual(len(report_docs), 2)
        for d in report_docs:
            self.assertEqual(d["status"], "current")

    def test_upload_v2_then_v1_out_of_order(self):
        v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")

        r2 = index_document(v2_path)
        self.assertEqual(r2["status"], "success")
        self.assertEqual(r2["doc_status"], "current")
        self.assertEqual(r2["version"], 2)

        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "superseded")
        self.assertEqual(r1["version"], 1)
        self.assertIn("notice", r1)
        self.assertIn("newer version", r1["notice"].lower())

        # v2 stays current
        doc_v2 = get_doc_by_family_version("leave_policy", 2)
        self.assertEqual(doc_v2["status"], "current")

        # v1 is superseded
        doc_v1 = get_doc_by_family_version("leave_policy", 1)
        self.assertEqual(doc_v1["status"], "superseded")

    def test_versioning_disabled_keeps_all_current(self):
        with patch.dict(os.environ, {"VERSIONING_ENABLED": "false"}):
            # Reset versioning-ready state for new env
            stores_mod._versioning_ready_dir = None
            ensure_versioning_ready()

            v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
            v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

            r1 = index_document(v1_path)
            self.assertEqual(r1["status"], "success")
            self.assertEqual(r1["doc_status"], "current")

            r2 = index_document(v2_path)
            self.assertEqual(r2["status"], "success")
            self.assertEqual(r2["doc_status"], "current")

            # Both stay current
            doc_v1 = get_doc_by_family_version("leave_policy", 1)
            self.assertEqual(doc_v1["status"], "current")
            doc_v2 = get_doc_by_family_version("leave_policy", 2)
            self.assertEqual(doc_v2["status"], "current")

    def test_embeddings_failure_on_v2_rolls_back_v1_stays_current(self):
        """If embeddings fail during v2 upload, v1 remains current and no v2 trace exists."""
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")
        v1_doc_id = r1["doc_id"]

        v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

        # Patch embeddings to raise on embed_documents call
        class FailingEmbeddings(_MockEmbeddings):
            def embed_documents(self, texts):
                raise RuntimeError("Embedding service unavailable")

        with patch.object(ingestion_mod, "get_embeddings", return_value=FailingEmbeddings()):
            with self.assertRaises(RuntimeError):
                index_document(v2_path)

        # v1 should still be current in SQLite
        doc_v1 = get_doc_by_family_version("leave_policy", 1)
        self.assertIsNotNone(doc_v1)
        self.assertEqual(doc_v1["status"], "current")
        self.assertEqual(doc_v1["doc_id"], v1_doc_id)

        # No v2 document should exist
        doc_v2 = get_doc_by_family_version("leave_policy", 2)
        self.assertIsNone(doc_v2)

        # No v2 parents in SQLite
        with get_sqlite_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM parents p JOIN documents d ON p.doc_id = d.doc_id "
                "WHERE d.doc_family = ? AND d.version = 2",
                ("leave_policy",)
            )
            self.assertEqual(cursor.fetchone()[0], 0)

        # No v2 points in Qdrant
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        v2_points = [pt for pt in points if pt.payload and pt.payload.get("doc_family") == "leave_policy" and pt.payload.get("version") == 2]
        self.assertEqual(len(v2_points), 0)

    def test_tokenless_filename_with_existing_different_source_rejected(self):
        """Filename without vN token, family has existing doc with different source -> rejected."""
        # First upload: explicit version token
        v1_path = self._write_txt("policy_v1.txt", "Version 1 content.")
        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")
        self.assertEqual(r1["version"], 1)
        self.assertEqual(r1["doc_family"], "policy")

        # Second upload: same family (policy), no version token, different source filename
        v2_no_token_path = self._write_txt("policy.txt", "Version 2 content without token.")
        r2 = index_document(v2_no_token_path)
        self.assertEqual(r2["status"], "rejected")
        self.assertIn("error", r2)
        self.assertIn("version token", r2["error"].lower())

        # Only v1 should exist
        docs = get_docs_by_family("policy")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["version"], 1)
        self.assertEqual(docs[0]["source"], "policy_v1.txt")

    def test_reupload_same_tokenless_filename_becomes_max_plus_one(self):
        """Re-upload exact same token-less filename with different content -> version max+1, supersedes old."""
        # First upload: no version token, becomes v1
        v1_path = self._write_txt("policy.txt", "Original policy content.")
        r1 = index_document(v1_path)
        self.assertEqual(r1["status"], "success")
        self.assertEqual(r1["doc_status"], "current")
        self.assertEqual(r1["version"], 1)
        self.assertEqual(r1["doc_family"], "policy")
        v1_doc_id = r1["doc_id"]

        # Re-upload SAME filename with different content -> should become v2 and supersede v1
        v2_path = self._write_txt("policy.txt", "Updated policy content.")
        r2 = index_document(v2_path)
        self.assertEqual(r2["status"], "success")
        self.assertEqual(r2["doc_status"], "current")
        self.assertEqual(r2["version"], 2)
        self.assertEqual(r2["doc_family"], "policy")
        self.assertNotEqual(r2["doc_id"], v1_doc_id)

        # v1 should be superseded
        doc_v1 = get_doc_by_family_version("policy", 1)
        self.assertIsNotNone(doc_v1)
        self.assertEqual(doc_v1["status"], "superseded")
        self.assertEqual(doc_v1["doc_id"], v1_doc_id)

        # v2 should be current
        doc_v2 = get_doc_by_family_version("policy", 2)
        self.assertIsNotNone(doc_v2)
        self.assertEqual(doc_v2["status"], "current")
        self.assertEqual(doc_v2["doc_id"], r2["doc_id"])

        # Qdrant: v1 superseded, v2 current
        scroll_result = self.client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        found_v1 = False
        found_v2 = False
        for pt in points:
            p = pt.payload or {}
            if p.get("doc_family") == "policy":
                if p.get("version") == 1:
                    found_v1 = True
                    self.assertEqual(p["status"], "superseded")
                elif p.get("version") == 2:
                    found_v2 = True
                    self.assertEqual(p["status"], "current")
        self.assertTrue(found_v1, "No Qdrant point found for policy v1")
        self.assertTrue(found_v2, "No Qdrant point found for policy v2")


class TestVersionStep5Retrieval(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="step5_retrieval_")
        self.environ_patch = patch.dict(os.environ, {"DATA_DIR": self.tmpdir, "RERANK_ENABLED": "false"})
        self.environ_patch.start()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        init_db()
        self.client = get_qdrant_client()
        self.embeddings_patch = patch.object(
            ingestion_mod, "get_embeddings", return_value=_MockEmbeddings()
        )
        self.embeddings_patch.start()

    def tearDown(self):
        self.embeddings_patch.stop()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        self.environ_patch.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_txt(self, name, content):
        path = Path(self.tmpdir) / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def test_detect_historical_query(self):
        """Test word-boundary regex for historical query detection."""
        from agentic_rag.nodes import detect_historical_query

        # Should match: explicit version references
        self.assertTrue(detect_historical_query("in v1"))
        self.assertTrue(detect_historical_query("previous version"))
        self.assertTrue(detect_historical_query("According to leave policy v1"))
        self.assertTrue(detect_historical_query("older version of the policy"))
        self.assertTrue(detect_historical_query("superseded document"))
        self.assertTrue(detect_historical_query("outdated version"))
        self.assertTrue(detect_historical_query("prior policy"))
        self.assertTrue(detect_historical_query("version 2"))
        self.assertTrue(detect_historical_query("V3"))  # case insensitive

        # Should NOT match: words containing version-like substrings
        self.assertFalse(detect_historical_query("threshold"))  # "thresh" contains "v" but not word boundary
        self.assertFalse(detect_historical_query("What is the annual leave?"))
        self.assertFalse(detect_historical_query("How many days of leave?"))
        self.assertFalse(detect_historical_query("inversion"))  # contains "version" but not word boundary
        self.assertFalse(detect_historical_query("reversion"))  # contains "version" but not word boundary

    def test_retrieve_parents_filters_by_status(self):
        """Default retrieve_parents returns only current; include_superseded=True returns both."""
        # Index v1 then v2 (v1 becomes superseded)
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
        v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

        index_document(v1_path)
        index_document(v2_path)

        # Default (include_superseded=False) should only return v2 parents
        parents_current = retrieve_parents("leave days", top_k=10, include_superseded=False)
        versions_found = set()
        for p in parents_current:
            # Get doc_id from parent, then check document status
            with get_sqlite_conn() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT version FROM documents WHERE doc_id = ?", (p["doc_id"],))
                row = cursor.fetchone()
                if row:
                    versions_found.add(row[0])
        self.assertEqual(versions_found, {2}, f"Expected only v2, got versions: {versions_found}")

        # include_superseded=True should return both v1 and v2 parents
        parents_all = retrieve_parents("leave days", top_k=10, include_superseded=True)
        versions_found_all = set()
        for p in parents_all:
            with get_sqlite_conn() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT version FROM documents WHERE doc_id = ?", (p["doc_id"],))
                row = cursor.fetchone()
                if row:
                    versions_found_all.add(row[0])
        self.assertEqual(versions_found_all, {1, 2}, f"Expected both v1 and v2, got versions: {versions_found_all}")

    def test_versioning_disabled_returns_both_versions(self):
        """When VERSIONING_ENABLED=false, retrieve_parents returns both versions regardless of include_superseded."""
        with patch.dict(os.environ, {"VERSIONING_ENABLED": "false"}):
            stores_mod._versioning_ready_dir = None
            ensure_versioning_ready()

            v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
            v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

            index_document(v1_path)
            index_document(v2_path)

            # Both should be returned even without include_superseded
            parents = retrieve_parents("leave days", top_k=10, include_superseded=False)
            versions_found = set()
            for p in parents:
                with get_sqlite_conn() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT version FROM documents WHERE doc_id = ?", (p["doc_id"],))
                    row = cursor.fetchone()
                    if row:
                        versions_found.add(row[0])
            self.assertEqual(versions_found, {1, 2}, f"Expected both v1 and v2 when versioning disabled, got: {versions_found}")

    def test_planner_node_sets_include_superseded(self):
        """planner_node sets include_superseded True for historical queries, False for normal."""
        from agentic_rag.nodes import planner_node
        from agentic_rag.state import AgentState

        # Test historical query
        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = type("obj", (object,), {
                "standalone_query": "What did leave policy v1 say?",
                "sub_queries": ["What did leave policy v1 say?"]
            })()
            
            state = {"messages": [], "summary": ""}
            result = planner_node(state)
            self.assertTrue(result["include_superseded"], "Historical query should set include_superseded=True")

        # Test normal query
        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = type("obj", (object,), {
                "standalone_query": "What is the annual leave?",
                "sub_queries": ["What is the annual leave?"]
            })()
            
            state = {"messages": [], "summary": ""}
            result = planner_node(state)
            self.assertFalse(result["include_superseded"], "Normal query should set include_superseded=False")

    def test_planner_node_historical_original_query_kept_when_rewrite_drops_v1(self):
        """When rewrite drops 'v1' but user message contains 'v1', include_superseded must be True."""
        from agentic_rag.nodes import planner_node

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            # Rewrite drops the "v1" reference
            mock_invoke.return_value = type("obj", (object,), {
                "standalone_query": "What did the leave policy say?",
                "sub_queries": ["What did the leave policy say?"]
            })()
            
            # User message contains "According to leave policy v1"
            from langchain_core.messages import HumanMessage
            state = {
                "messages": [HumanMessage(content="According to leave policy v1, how many days?")],
                "summary": ""
            }
            result = planner_node(state)
            self.assertTrue(result["include_superseded"], "Original user query with v1 should set include_superseded=True even if rewrite drops it")

    def test_planner_node_historical_exception_path(self):
        """When planner call raises, include_superseded should still be True for a 'v1' question."""
        from agentic_rag.nodes import planner_node

        with patch("agentic_rag.nodes.gateway_invoke", side_effect=RuntimeError("LLM failed")):
            from langchain_core.messages import HumanMessage
            state = {
                "messages": [HumanMessage(content="What did leave policy v1 say?")],
                "summary": ""
            }
            result = planner_node(state)
            self.assertTrue(result["include_superseded"], "Exception path should detect historical query from original user question")

    def test_verify_citations_keeps_model_version_when_exact_match(self):
        """verify_citations keeps model's version when exact (source, page, version) parent exists."""
        from agentic_rag.nodes import verify_citations

        # Two parents with same source/page but different versions
        parents = [
            {"source": "policy.txt", "page": 1, "version": 1, "parent_id": "p1", "text": "v1 content"},
            {"source": "policy.txt", "page": 1, "version": 2, "parent_id": "p2", "text": "v2 content"},
        ]

        # Model writes v1 explicitly -> should stay v1
        answer = "The policy states X [policy.txt, v1, p.1]."
        cleaned = verify_citations(answer, parents)
        self.assertIn("[policy.txt, v1, p.1]", cleaned, "Model's explicit v1 should be kept when exact parent exists")

        # Model writes without version -> should pick highest version (v2)
        answer2 = "The policy states Y [policy.txt, p.1]."
        cleaned2 = verify_citations(answer2, parents)
        self.assertIn("[policy.txt, v2, p.1]", cleaned2, "Without model version, should pick highest version v2")

    def test_generate_node_conflict_resolver_skipped_when_include_superseded(self):
        """Conflict resolver skipped when include_superseded=True."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        # Mock gateway_invoke to return a simple answer
        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = AIMessage(content="Answer based on docs.")
            
            # State with include_superseded=True and multiple versions
            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": True,  # Should skip conflict resolution
                "version_conflicts": [],
            }
            
            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    result = generate_node(state)
                    # Should NOT have version conflict note since include_superseded=True
                    answer = result["messages"][0].content
                    self.assertNotIn("version conflict", answer.lower(), "Conflict resolver should be skipped when include_superseded=True")
                    self.assertEqual(result["version_conflicts"], [], "No version conflicts should be recorded when include_superseded=True")

    def test_generate_node_conflict_resolver_skipped_when_versioning_disabled(self):
        """Conflict resolver skipped when versioning disabled."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = AIMessage(content="Answer based on docs.")
            
            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": [],
            }
            
            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=False):  # Versioning disabled
                    result = generate_node(state)
                    answer = result["messages"][0].content
                    self.assertNotIn("version conflict", answer.lower(), "Conflict resolver should be skipped when versioning disabled")
                    self.assertEqual(result["version_conflicts"], [], "No version conflicts when versioning disabled")

    def test_generate_node_conflict_resolver_keeps_highest_version(self):
        """Conflict resolver keeps highest version per doc_family and adds note."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = AIMessage(content="Answer based on docs.")
            
            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2},
                        {"parent_id": "p3", "doc_id": "d3", "source": "other.txt", "page": 1, "text": "other", "is_relevant": True, "doc_family": "other", "version": 1},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": [],
            }
            
            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    result = generate_node(state)
                    answer = result["messages"][0].content
                    self.assertIn("version conflict", answer.lower(), "Should have version conflict note")
                    self.assertIn("policy: kept v2, dropped v1", result["version_conflicts"], "Should record conflict for policy family")
                    # Should only have v2 for policy and v1 for other
                    # Note: We can't easily verify which parents were passed to LLM without more mocking

    def test_retrieve_parents_returns_parents_with_metadata_keys(self):
        """retrieve_parents returns parents with doc_family, version, status keys; default returns only v2."""
        # Index v1 then v2 (v1 becomes superseded)
        v1_path = self._write_txt("leave_policy_v1.txt", "Employees get 15 days of leave.")
        v2_path = self._write_txt("leave_policy_v2.txt", "Employees get 21 days of leave.")

        index_document(v1_path)
        index_document(v2_path)

        # Default (include_superseded=False) should only return v2 parents
        parents_current = retrieve_parents("leave days", top_k=10, include_superseded=False)
        self.assertGreater(len(parents_current), 0, "Should retrieve at least one parent")
        for p in parents_current:
            self.assertIn("doc_family", p, "Parent should have doc_family key")
            self.assertIn("version", p, "Parent should have version key")
            self.assertIn("status", p, "Parent should have status key")
            self.assertEqual(p["doc_family"], "leave_policy")
            self.assertEqual(p["version"], 2)
            self.assertEqual(p["status"], "current")

        # include_superseded=True should return both v1 and v2 parents
        parents_all = retrieve_parents("leave days", top_k=10, include_superseded=True)
        self.assertGreater(len(parents_all), 0, "Should retrieve at least one parent")
        versions_found = set()
        for p in parents_all:
            self.assertIn("doc_family", p, "Parent should have doc_family key")
            self.assertIn("version", p, "Parent should have version key")
            self.assertIn("status", p, "Parent should have status key")
            self.assertEqual(p["doc_family"], "leave_policy")
            versions_found.add(p["version"])
        self.assertEqual(versions_found, {1, 2}, f"Expected both v1 and v2, got versions: {versions_found}")
        # Check statuses
        statuses = {p["version"]: p["status"] for p in parents_all}
        self.assertEqual(statuses[1], "superseded")
        self.assertEqual(statuses[2], "current")

    def test_generate_node_context_block_label_with_version_status(self):
        """Context blocks for parents with version should include SOURCE, VERSION, STATUS, PAGE."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        captured_prompts = []

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            def capture_prompt(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
                if node_name == "generate_node":
                    captured_prompts.append(messages[1]["content"])
                return AIMessage(content="Answer.")

            mock_invoke.side_effect = capture_prompt

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "leave_policy_v2.txt", "page": 1, "text": "v2 content", "is_relevant": True, "doc_family": "leave_policy", "version": 2, "status": "current"},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": [],
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    generate_node(state)

            self.assertEqual(len(captured_prompts), 1)
            user_prompt = captured_prompts[0]
            self.assertIn("[SOURCE: leave_policy_v2.txt | VERSION: 2 | STATUS: current | PAGE: 1]", user_prompt,
                         "Context block should have versioned label")

    def test_generate_node_context_block_label_without_version(self):
        """Context blocks for parents without version should keep old label format."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        captured_prompts = []

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            def capture_prompt(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
                if node_name == "generate_node":
                    captured_prompts.append(messages[1]["content"])
                return AIMessage(content="Answer.")

            mock_invoke.side_effect = capture_prompt

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "content", "is_relevant": True, "doc_family": None, "version": None, "status": None},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": [],
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    generate_node(state)

            self.assertEqual(len(captured_prompts), 1)
            user_prompt = captured_prompts[0]
            self.assertIn("[Document: policy.txt, Page: 1]", user_prompt,
                         "Context block without version should use old label format")

    def test_generate_node_system_prompt_rule_when_include_superseded_true(self):
        """When include_superseded=True, system prompt should contain the multiple-versions rule."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        captured_messages = []

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            def capture_messages(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
                if node_name == "generate_node":
                    captured_messages.append(messages)
                return AIMessage(content="Answer.")

            mock_invoke.side_effect = capture_messages

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1, "status": "superseded"},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2, "status": "current"},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": True,  # This should trigger the extra rule
                "version_conflicts": [],
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    generate_node(state)

            self.assertEqual(len(captured_messages), 1)
            system_msg = captured_messages[0][0]["content"]
            self.assertIn("The context may contain several versions of the same document", system_msg,
                         "System prompt should include multiple-versions rule when include_superseded=True")
            self.assertIn("Answer for the version the user asked about", system_msg)
            self.assertIn("If no version is named, prefer the highest version", system_msg)

    def test_generate_node_system_prompt_rule_absent_when_include_superseded_false(self):
        """When include_superseded=False, system prompt should NOT contain the multiple-versions rule."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        captured_messages = []

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            def capture_messages(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
                if node_name == "generate_node":
                    captured_messages.append(messages)
                return AIMessage(content="Answer.")

            mock_invoke.side_effect = capture_messages

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1, "status": "superseded"},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2, "status": "current"},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,  # This should NOT trigger the extra rule
                "version_conflicts": [],
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    generate_node(state)

            self.assertEqual(len(captured_messages), 1)
            system_msg = captured_messages[0][0]["content"]
            self.assertNotIn("The context may contain several versions of the same document", system_msg,
                            "System prompt should NOT include multiple-versions rule when include_superseded=False")

    def test_generate_node_conflict_resolver_captures_prompt_v2_only(self):
        """Conflict resolver: v2 text appears in prompt, v1 text does NOT, other family text still appears."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        captured_prompts = []

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            def capture_prompt(messages, model_type, temperature, max_tokens, structured_output=None, node_name="unknown"):
                if node_name == "generate_node":
                    captured_prompts.append(messages[1]["content"])
                return AIMessage(content="Answer.")

            mock_invoke.side_effect = capture_prompt

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "V1_TEXT_SHOULD_BE_DROPPED", "is_relevant": True, "doc_family": "policy", "version": 1, "status": "superseded"},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "V2_TEXT_SHOULD_BE_KEPT", "is_relevant": True, "doc_family": "policy", "version": 2, "status": "current"},
                        {"parent_id": "p3", "doc_id": "d3", "source": "other.txt", "page": 1, "text": "OTHER_FAMILY_TEXT_SHOULD_BE_KEPT", "is_relevant": True, "doc_family": "other", "version": 1, "status": "current"},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": [],
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    generate_node(state)

            self.assertEqual(len(captured_prompts), 1)
            user_prompt = captured_prompts[0]
            self.assertIn("V2_TEXT_SHOULD_BE_KEPT", user_prompt, "v2 text should appear in prompt")
            self.assertNotIn("V1_TEXT_SHOULD_BE_DROPPED", user_prompt, "v1 text should NOT appear in prompt")
            self.assertIn("OTHER_FAMILY_TEXT_SHOULD_BE_KEPT", user_prompt, "other family text should still appear")

    def test_generate_node_conflict_resolver_no_duplicate_conflicts(self):
        """Conflict resolver should not add the same conflict string twice if called multiple times."""
        from agentic_rag.nodes import generate_node
        from langchain_core.messages import AIMessage

        with patch("agentic_rag.nodes.gateway_invoke") as mock_invoke:
            mock_invoke.return_value = AIMessage(content="Answer based on docs.")

            state = {
                "query": "Test query",
                "summary": "",
                "retrieval_results": [{
                    "sub_query_id": "sq_0",
                    "sub_query": "Test query",
                    "parents": [
                        {"parent_id": "p1", "doc_id": "d1", "source": "policy.txt", "page": 1, "text": "v1", "is_relevant": True, "doc_family": "policy", "version": 1, "status": "superseded"},
                        {"parent_id": "p2", "doc_id": "d2", "source": "policy.txt", "page": 1, "text": "v2", "is_relevant": True, "doc_family": "policy", "version": 2, "status": "current"},
                    ],
                    "attempt": 0
                }],
                "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "Test query", "sufficient": True, "missing_info": "None"}],
                "baseline": False,
                "include_superseded": False,
                "version_conflicts": ["policy: kept v2, dropped v1"],  # Pre-existing conflict
            }

            with patch("agentic_rag.nodes.is_baseline_mode", return_value=False):
                with patch("agentic_rag.nodes.is_versioning_enabled", return_value=True):
                    result = generate_node(state)

            # Should not add duplicate
            self.assertEqual(result["version_conflicts"].count("policy: kept v2, dropped v1"), 1,
                            "Conflict string should not be duplicated")

    def test_verify_citations_max_safe_for_none_version(self):
        """verify_citations max() should be safe when parent version is None."""
        from agentic_rag.nodes import verify_citations

        # Two parents with same source/page but version=None
        parents = [
            {"source": "policy.txt", "page": 1, "version": None, "parent_id": "p1", "text": "content1"},
            {"source": "policy.txt", "page": 1, "version": None, "parent_id": "p2", "text": "content2"},
        ]

        # Model writes without version -> should not crash, returns plain form
        answer = "The policy states Y [policy.txt, p.1]."
        cleaned = verify_citations(answer, parents)
        self.assertIn("[policy.txt, p.1]", cleaned, "Should handle None version gracefully")

        # One with version, one without
        parents2 = [
            {"source": "policy.txt", "page": 1, "version": 2, "parent_id": "p1", "text": "v2 content"},
            {"source": "policy.txt", "page": 1, "version": None, "parent_id": "p2", "text": "no version content"},
        ]
        answer2 = "The policy states Z [policy.txt, p.1]."
        cleaned2 = verify_citations(answer2, parents2)
        self.assertIn("[policy.txt, v2, p.1]", cleaned2, "Should prefer parent with version when other has None")


if __name__ == "__main__":
    unittest.main()
