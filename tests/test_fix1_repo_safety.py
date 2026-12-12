"""Test for Fix 1: Repo safety and sample_docs location."""

import subprocess
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class TestRepoSafety(unittest.TestCase):
    def test_sample_docs_moved_to_root(self):
        root_sample_docs = BASE_DIR / "sample_docs"
        old_sample_docs = BASE_DIR / "data" / "sample_docs"

        self.assertTrue(root_sample_docs.is_dir(), "Root sample_docs/ directory must exist")
        self.assertFalse(old_sample_docs.exists(), "Old data/sample_docs/ directory must be removed")

        expected_files = {
            "cloud_architecture.pdf",
            "distributed_systems_engineering.pdf",
            "machine_learning_systems.pdf",
            "quantum_computing.pdf",
            "security_policy_injection.txt",
        }
        actual_files = {p.name for p in root_sample_docs.iterdir() if p.is_file()}
        self.assertTrue(expected_files.issubset(actual_files), f"Missing sample docs: {expected_files - actual_files}")

    def test_gitignore_and_env_safety(self):
        # .env and data/ must be ignored; sample_docs/ must NOT be ignored
        res_env = subprocess.run(["git", "check-ignore", ".env"], cwd=BASE_DIR, capture_output=True, text=True)
        self.assertEqual(res_env.returncode, 0, ".env must be ignored by git")

        res_data = subprocess.run(["git", "check-ignore", "data/test.txt"], cwd=BASE_DIR, capture_output=True, text=True)
        self.assertEqual(res_data.returncode, 0, "data/ must remain ignored by git")

        res_sample = subprocess.run(
            ["git", "check-ignore", "sample_docs/quantum_computing.pdf"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_sample.returncode, 0, "sample_docs/ must NOT be ignored by git")

        # .env must never appear in git history
        res_log = subprocess.run(
            ["git", "log", "--all", "--full-history", "--", ".env"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_log.stdout.strip(), "", ".env must never appear in git commit history")

    def test_code_references_updated(self):
        for rel_path in ["tests/test_full_flow.py", "eval.py", "docs/architecture.md"]:
            content = (BASE_DIR / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("data/sample_docs", content, f"{rel_path} still references data/sample_docs")
            self.assertNotIn('"data" / "sample_docs"', content, f"{rel_path} still references data / sample_docs")
            self.assertIn("sample_docs", content, f"{rel_path} should reference sample_docs")
        readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("data/sample_docs", readme, "README.md still references data/sample_docs")


if __name__ == "__main__":
    unittest.main()
