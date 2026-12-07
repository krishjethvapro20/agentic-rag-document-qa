"""Offline unit tests for Step 3: versioned scoring helpers.

Tests compute_stale_answer_rate (word-boundary matching, no false substring
positives) and compute_citation_version_correctness on synthetic answers.
No network, no real LLM calls, no real data/ folder access.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from eval import compute_stale_answer_rate, compute_citation_version_correctness


class TestVersionStep3Scoring(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="step3_eval_")
        self.environ_patch = patch.dict(os.environ, {"DATA_DIR": self.tmpdir})
        self.environ_patch.start()

    def tearDown(self):
        self.environ_patch.stop()

    # --- compute_stale_answer_rate ---

    def test_stale_answer_rate_detects_forbidden_v1_value(self):
        answer = "Employees get 15 days of annual leave per year."
        rate = compute_stale_answer_rate(answer, ["15 days"])
        self.assertEqual(rate, 1.0)

    def test_stale_answer_rate_clean_when_no_forbidden(self):
        answer = "Employees get 20 days of annual leave per year."
        rate = compute_stale_answer_rate(answer, ["15 days", "10 days"])
        self.assertEqual(rate, 0.0)

    def test_stale_answer_rate_word_boundary_no_partial_match(self):
        # '1500' contains '150' but must NOT match the forbidden value '150'
        answer = "The total is 1500 dollars."
        rate = compute_stale_answer_rate(answer, ["150"])
        self.assertEqual(rate, 0.0, "Partial substring '150' inside '1500' must not count as stale")

    def test_stale_answer_rate_word_boundary_exact_match(self):
        answer = "The limit is 150 dollars."
        rate = compute_stale_answer_rate(answer, ["150"])
        self.assertEqual(rate, 1.0, "Exact word '150' must count as stale")

    def test_stale_answer_rate_case_insensitive(self):
        answer = "Employees get 15 Days of leave."
        rate = compute_stale_answer_rate(answer, ["15 days"])
        self.assertEqual(rate, 1.0)

    def test_stale_answer_rate_empty_answer(self):
        self.assertEqual(compute_stale_answer_rate("", ["15 days"]), 0.0)
        self.assertEqual(compute_stale_answer_rate(None, ["15 days"]), 0.0)

    def test_stale_answer_rate_empty_forbidden_list(self):
        self.assertEqual(compute_stale_answer_rate("15 days leave", []), 0.0)

    # --- compute_citation_version_correctness ---

    def test_citation_version_correctness_matches_expected(self):
        answer = "See [leave_policy_v2.txt, v2, p.1] for details."
        self.assertEqual(compute_citation_version_correctness(answer, 2), 1.0)

    def test_citation_version_correctness_wrong_version(self):
        answer = "See [leave_policy_v1.txt, v1, p.1] for details."
        self.assertEqual(compute_citation_version_correctness(answer, 2), 0.0)

    def test_citation_version_correctness_spaced_brackets(self):
        answer = "See [ leave_policy_v2.txt, v2, p.1 ] for details."
        self.assertEqual(compute_citation_version_correctness(answer, 2), 1.0)

    def test_citation_version_correctness_no_citation(self):
        answer = "The answer is 20 days."
        self.assertEqual(compute_citation_version_correctness(answer, 2), 0.0)

    def test_citation_version_correctness_empty_answer(self):
        self.assertEqual(compute_citation_version_correctness("", 2), 0.0)
        self.assertEqual(compute_citation_version_correctness(None, 2), 0.0)

    def test_citation_version_correctness_none_version(self):
        self.assertEqual(compute_citation_version_correctness("[file, v2, p.1]", None), 0.0)

    def test_citation_version_correctness_punctuation_variants(self):
        self.assertEqual(
            compute_citation_version_correctness("[file.pdf, v2, p.3]", 2), 1.0
        )
        self.assertEqual(
            compute_citation_version_correctness("[file.pdf, v2, p.3].", 2), 1.0
        )
        self.assertEqual(
            compute_citation_version_correctness("p. [file.pdf, v2, p.3]", 2), 1.0
        )


if __name__ == "__main__":
    unittest.main()
