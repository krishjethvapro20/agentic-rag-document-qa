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

    # --- $ regex fix tests ---

    def test_stale_answer_rate_dollar_sign_exact_match(self):
        answer = "limit is $50 per day"
        rate = compute_stale_answer_rate(answer, ["$50"])
        self.assertEqual(rate, 1.0)

    def test_stale_answer_rate_dollar_sign_no_partial_match(self):
        answer = "limit is $500"
        rate = compute_stale_answer_rate(answer, ["$50"])
        self.assertEqual(rate, 0.0, "Partial match $50 inside $500 must not count")

    def test_stale_answer_rate_no_match_unrelated(self):
        answer = "see p.2"
        rate = compute_stale_answer_rate(answer, ["2 weeks"])
        self.assertEqual(rate, 0.0)

    # --- eval_set.json validation test ---

    def test_eval_set_structure_and_forbidden_values(self):
        import json
        eval_path = BASE_DIR / "sample_docs_versioned" / "eval_set.json"
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_set = json.load(f)

        # 20 questions
        self.assertEqual(len(eval_set), 20)

        # Category counts: 10 simple, 4 cross_doc, 4 historical, 2 unanswerable
        cat_counts = {}
        for item in eval_set:
            cat = item.get("category")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        self.assertEqual(cat_counts.get("simple", 0), 10)
        self.assertEqual(cat_counts.get("cross_doc", 0), 4)
        self.assertEqual(cat_counts.get("historical", 0), 4)
        self.assertEqual(cat_counts.get("unanswerable", 0), 2)

        # Load v1 and v2 policy texts
        v1_texts = {
            "leave_policy": (BASE_DIR / "sample_docs_versioned" / "leave_policy_v1.txt").read_text(encoding="utf-8"),
            "expense_policy": (BASE_DIR / "sample_docs_versioned" / "expense_policy_v1.txt").read_text(encoding="utf-8"),
        }
        v2_texts = {
            "leave_policy": (BASE_DIR / "sample_docs_versioned" / "leave_policy_v2.txt").read_text(encoding="utf-8"),
            "expense_policy": (BASE_DIR / "sample_docs_versioned" / "expense_policy_v2.txt").read_text(encoding="utf-8"),
        }

        for item in eval_set:
            forbidden = item.get("forbidden_v1_values", [])
            if not forbidden:
                continue

            for val in forbidden:
                # No bare numbers (must contain non-digit like $, days, weeks, etc.)
                self.assertFalse(
                    val.strip().isdigit(),
                    f"Forbidden value '{val}' in question {item['id']} is a bare number"
                )
                # Appears in at least one v1 text
                found_in_v1 = any(val in v1_texts[pol] for pol in v1_texts)
                self.assertTrue(
                    found_in_v1,
                    f"Forbidden value '{val}' not found in any v1 text for question {item['id']}"
                )
                # Does NOT appear in the corresponding v2 text(s)
                for pol in v1_texts:
                    if val in v1_texts[pol]:
                        self.assertNotIn(
                            val, v2_texts[pol],
                            f"Forbidden value '{val}' incorrectly found in v2 text for {pol}"
                        )

    # --- ground_truth validation test ---

    def test_ground_truth_numbers_appear_in_correct_version_text(self):
        import json
        import re
        eval_path = BASE_DIR / "sample_docs_versioned" / "eval_set.json"
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_set = json.load(f)

        # Load v1 and v2 policy texts
        v1_texts = {
            "leave_policy": (BASE_DIR / "sample_docs_versioned" / "leave_policy_v1.txt").read_text(encoding="utf-8"),
            "expense_policy": (BASE_DIR / "sample_docs_versioned" / "expense_policy_v1.txt").read_text(encoding="utf-8"),
        }
        v2_texts = {
            "leave_policy": (BASE_DIR / "sample_docs_versioned" / "leave_policy_v2.txt").read_text(encoding="utf-8"),
            "expense_policy": (BASE_DIR / "sample_docs_versioned" / "expense_policy_v2.txt").read_text(encoding="utf-8"),
        }

        # Match number-with-unit tokens: $75, 21 days, 4 weeks, 3 consecutive days, etc.
        token_re = re.compile(r"(?<!\w)(\$\d+|\d+(?: consecutive)? (?:days|weeks))(?!\w)")

        for item in eval_set:
            # Skip unanswerable questions (no expected_version)
            expected_version = item.get("expected_version")
            if expected_version is None:
                continue

            ground_truth = item.get("ground_truth", "")
            if not ground_truth:
                continue

            tokens = token_re.findall(ground_truth)

            for token in tokens:
                # Check against all relevant policy texts for the expected version
                found = False
                for policy in ["leave_policy", "expense_policy"]:
                    text = v2_texts[policy] if expected_version == 2 else v1_texts[policy]
                    if token in text:
                        found = True
                        break

                self.assertTrue(
                    found,
                    f"Ground truth token '{token}' from question {item['id']} "
                    f"not found in any {expected_version} policy text"
                )


if __name__ == "__main__":
    unittest.main()
