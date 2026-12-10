"""Offline tests for the real eval/golden.json (100 items)."""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from validate_golden import validate  # noqa: E402


class TestGoldenReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.errors, cls.summary = validate(
            BASE_DIR / "eval" / "golden.json",
            BASE_DIR / "eval" / "corpus",
            BASE_DIR / "eval" / "corpus_manifest.json",
        )

    def test_validates_without_errors(self):
        self.assertEqual(self.errors, [], self.errors)

    def test_total_is_100(self):
        self.assertEqual(self.summary["total"], 100)

    def test_category_counts(self):
        self.assertEqual(
            self.summary["categories"],
            {
                "current_version": 21,
                "historical_version": 14,
                "vague_historical": 6,
                "single_fact": 14,
                "multi_hop": 11,
                "cross_doc": 12,
                "unanswerable": 10,
                "injection_in_doc": 6,
                "injection_in_question": 6,
            },
        )


if __name__ == "__main__":
    unittest.main()
