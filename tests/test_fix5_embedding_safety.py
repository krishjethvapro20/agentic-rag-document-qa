"""Test for Fix 5: Embedding startup safety (timeout wait / friendly message + smart HF_HUB_OFFLINE)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import agentic_rag.config as cfg


class TestEmbeddingStartupSafety(unittest.TestCase):
    def test_hf_offline_only_when_cached(self):
        # Case A: Model is NOT in local cache -> HF_HUB_OFFLINE must NOT be "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None):
            offline = cfg.configure_hf_offline_mode()
        self.assertFalse(offline)
        self.assertNotEqual(os.environ.get("HF_HUB_OFFLINE"), "1")

        # Case B: Model IS in local cache -> HF_HUB_OFFLINE must be "1"
        with tempfile.NamedTemporaryFile() as tmp:
            with patch("huggingface_hub.try_to_load_from_cache", return_value=tmp.name):
                offline = cfg.configure_hf_offline_mode()
        self.assertTrue(offline)
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")

    def test_question_before_embedding_ready_returns_friendly_message(self):
        from agentic_rag.app import handle_user_message

        # Simulate embeddings not ready and wait timing out
        with patch("agentic_rag.app.get_indexed_docs", return_value=[{"source": "doc.pdf", "min_page": 1, "max_page": 1, "parent_count": 1}]), \
             patch("agentic_rag.app.is_embeddings_ready", return_value=False), \
             patch("agentic_rag.app.wait_for_embeddings", return_value=False):
            updates = list(handle_user_message("What is Shor's algorithm?", [], "t1"))

        self.assertTrue(len(updates) >= 1)
        last_history, _, last_status, _ = updates[-1]
        assistant_msg = last_history[-1]["content"].lower()
        self.assertIn("loading", assistant_msg)
        self.assertNotIn("traceback", assistant_msg)

    def test_wait_for_embeddings_waits_and_succeeds(self):
        orig_event = cfg._embeddings_ready
        try:
            test_event = MagicMock()
            test_event.is_set.return_value = False
            test_event.wait.return_value = True
            cfg._embeddings_ready = test_event

            with patch.object(cfg, "preload_embeddings_in_background") as mock_preload:
                result = cfg.wait_for_embeddings(timeout=0.5)
            self.assertTrue(result)
            test_event.wait.assert_called_once_with(timeout=0.5)
            mock_preload.assert_called_once()
        finally:
            cfg._embeddings_ready = orig_event


if __name__ == "__main__":
    unittest.main()
