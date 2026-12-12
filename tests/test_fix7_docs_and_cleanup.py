"""Test for Fix 7: Docs regeneration, README wording, and dead code removal."""

import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class TestDocsAndCleanup(unittest.TestCase):
    def test_old_status_report_removed_and_new_status_exists(self):
        self.assertFalse((BASE_DIR / "STATUS_REPORT.md").exists(), "Old STATUS_REPORT.md must be deleted")
        status_path = BASE_DIR / "STATUS.md"
        self.assertTrue(status_path.is_file(), "New STATUS.md must exist")

        content = status_path.read_text(encoding="utf-8")
        for expected in [
            "summarize_check",
            "planner",
            "retrieve_worker",
            "grader",
            "reframe",
            "generate",
            "PARENT_TOKENS = 1000",
            "CHILD_TOKENS = 200",
            "CHILD_TOP_K = 6",
            "MAX_RETRIES = 1",
            "MAX_SUB_QUERIES = 3",
        ]:
            self.assertIn(expected, content, f"STATUS.md missing '{expected}'")

    def test_readme_retrieval_workers_wording(self):
        arch = (BASE_DIR / "docs" / "architecture.md").read_text(encoding="utf-8")
        readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("parallel retrieval workers (LangGraph Send, map-reduce)", arch)
        for doc in (arch, readme):
            self.assertNotIn("retrieval agent", doc.lower())
            self.assertNotIn("worker agent", doc.lower())

    def test_no_dead_code_in_python_files(self):
        dead_symbols = ["RefineOutput", "refined_context", "allow_only_1_reframe", "doc_hashes"]
        for py_file in BASE_DIR.rglob("*.py"):
            if any(part in {".venv", "venv", "data", "data_eval", "__pycache__", ".git"} for part in py_file.parts):
                continue
            if py_file.name == "test_fix7_docs_and_cleanup.py":
                continue
            text = py_file.read_text(encoding="utf-8")
            for sym in dead_symbols:
                self.assertNotIn(sym, text, f"Dead symbol '{sym}' found in {py_file}")


if __name__ == "__main__":
    unittest.main()
