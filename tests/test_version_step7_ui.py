import os, tempfile, shutil, unittest, uuid
from unittest.mock import patch
import agentic_rag.stores as stores_mod
from agentic_rag.stores import init_db, close_qdrant, get_qdrant_client, store_document_metadata, QDRANT_COLLECTION_NAME
from qdrant_client.http import models
import agentic_rag.app as app_mod


class TestStep7UI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="step7_ui_")
        self.env = patch.dict(os.environ, {"DATA_DIR": self.tmpdir})
        self.env.start()
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        init_db()
        self.client = get_qdrant_client()
        self.d1 = str(uuid.uuid4()); self.d2 = str(uuid.uuid4()); self.d3 = str(uuid.uuid4())
        store_document_metadata(self.d1, "a.pdf", "a", 1, None, "superseded")
        store_document_metadata(self.d2, "a.pdf", "a", 2, None, "current")
        store_document_metadata(self.d3, "b.pdf", "b", 1, None, "current")
        for did, status, ver, family, source in (
            (self.d1, "superseded", 1, "a", "a.pdf"),
            (self.d2, "current", 2, "a", "a.pdf"),
            (self.d3, "current", 1, "b", "b.pdf"),
        ):
            self.client.upsert(collection_name=QDRANT_COLLECTION_NAME, points=[models.PointStruct(id=did, vector=[0.1]*384, payload={"doc_id": did, "doc_family": family, "version": ver, "status": status, "source": source})])

    def tearDown(self):
        close_qdrant()
        stores_mod._versioning_ready_dir = None
        self.env.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_a_blocked_only_current(self):
        msg, table, choices = app_mod.handle_mark_superseded(self.d3)
        self.assertIn("Blocked", msg)

    def test_b_mark_older_superseded(self):
        msg, table, choices = app_mod.handle_mark_superseded(self.d1)
        self.assertNotIn("Blocked", msg)
        from agentic_rag.stores import get_indexed_docs
        docs = {d["doc_id"]: d for d in get_indexed_docs()}
        self.assertEqual(docs[self.d1]["status"], "superseded")
        pt = self.client.retrieve(collection_name=QDRANT_COLLECTION_NAME, ids=[self.d1], with_payload=True)[0]
        self.assertEqual(pt.payload["status"], "superseded")

    def test_c_delete_promotes(self):
        msg, table, choices = app_mod.handle_delete_document(self.d2)
        self.assertIn("v1", msg)
        from agentic_rag.stores import get_indexed_docs
        docs = {d["doc_id"]: d for d in get_indexed_docs()}
        self.assertEqual(docs[self.d1]["status"], "current")
        pt = self.client.retrieve(collection_name=QDRANT_COLLECTION_NAME, ids=[self.d1], with_payload=True)[0]
        self.assertEqual(pt.payload["status"], "current")

    def test_d_table_columns(self):
        md = app_mod.format_indexed_docs_markdown()
        self.assertIn("Family", md)
        self.assertIn("Version", md)
        self.assertIn("Status", md)

    def test_e_demo_mode(self):
        from agentic_rag.stores import get_indexed_docs
        before = {d["doc_id"]: d["status"] for d in get_indexed_docs()}
        with patch.dict(os.environ, {"DEMO_MODE": "true"}):
            msg1, _, _ = app_mod.handle_mark_superseded(self.d1)
            msg2, _, _ = app_mod.handle_delete_document(self.d1)
            msg3, _ = app_mod.handle_file_upload([])
            self.assertIn("DEMO", msg1.upper())
            self.assertIn("DEMO", msg2.upper())
            self.assertIn("DEMO", msg3.upper())
        after = {d["doc_id"]: d["status"] for d in get_indexed_docs()}
        self.assertEqual(before, after)
        ids = [d["doc_id"] for d in get_indexed_docs()]
        self.assertIn(self.d1, ids)


    def test_f_dropdown_choices(self):
        choices = app_mod._dropdown_choices()
        self.assertTrue(all(isinstance(c, tuple) for c in choices))
        for (label, val) in choices:
            self.assertRegex(label, r".* \(v\d+ - \w+\)")
            self.assertIn(val, (self.d1, self.d2, self.d3))