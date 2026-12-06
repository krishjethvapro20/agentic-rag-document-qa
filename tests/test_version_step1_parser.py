"""Offline unit tests for Step 1: Filename version metadata parser."""

import unittest
from agentic_rag.ingestion import parse_version_metadata


class TestVersionParser(unittest.TestCase):
    def test_explicit_v_tokens(self):
        r1 = parse_version_metadata("leave_policy_v1.txt")
        self.assertEqual(r1["doc_family"], "leave_policy")
        self.assertEqual(r1["version"], 1)
        self.assertIsNone(r1["effective_date"])
        self.assertTrue(r1["has_explicit_version"])

        r2 = parse_version_metadata("leave_policy_v2.txt")
        self.assertEqual(r2["doc_family"], "leave_policy")
        self.assertEqual(r2["version"], 2)
        self.assertTrue(r2["has_explicit_version"])

    def test_date_and_version_combined(self):
        r3 = parse_version_metadata("handbook_2026-01-15_v3.pdf")
        self.assertEqual(r3["doc_family"], "handbook")
        self.assertEqual(r3["version"], 3)
        self.assertEqual(r3["effective_date"], "2026-01-15")
        self.assertTrue(r3["has_explicit_version"])

    def test_rev_and_version_tokens(self):
        r_rev = parse_version_metadata("design_spec_rev3.pdf")
        self.assertEqual(r_rev["doc_family"], "design_spec")
        self.assertEqual(r_rev["version"], 3)
        self.assertTrue(r_rev["has_explicit_version"])

        r_ver = parse_version_metadata("security_guide_version_4.txt")
        self.assertEqual(r_ver["doc_family"], "security_guide")
        self.assertEqual(r_ver["version"], 4)
        self.assertTrue(r_ver["has_explicit_version"])

    def test_upload_order_fallback_when_no_token(self):
        first = parse_version_metadata("skybasket_handbook.pdf", existing_max_version=0)
        self.assertEqual(first["doc_family"], "skybasket_handbook")
        self.assertEqual(first["version"], 1)
        self.assertFalse(first["has_explicit_version"])

        second = parse_version_metadata("skybasket_handbook.pdf", existing_max_version=1)
        self.assertEqual(second["doc_family"], "skybasket_handbook")
        self.assertEqual(second["version"], 2)
        self.assertFalse(second["has_explicit_version"])

    def test_non_version_words_not_parsed_as_versions(self):
        r_rev_notes = parse_version_metadata("review_notes.pdf")
        self.assertEqual(r_rev_notes["doc_family"], "review_notes")
        self.assertEqual(r_rev_notes["version"], 1)
        self.assertFalse(r_rev_notes["has_explicit_version"])

        r_preview = parse_version_metadata("preview.pdf")
        self.assertEqual(r_preview["doc_family"], "preview")
        self.assertEqual(r_preview["version"], 1)
        self.assertFalse(r_preview["has_explicit_version"])

    def test_date_only_filename_keeps_distinct_family(self):
        d1 = parse_version_metadata("report_2025-01-01.pdf")
        d2 = parse_version_metadata("report_2026-01-01.pdf")
        self.assertEqual(d1["effective_date"], "2025-01-01")
        self.assertEqual(d2["effective_date"], "2026-01-01")
        self.assertNotEqual(d1["doc_family"], d2["doc_family"])
        self.assertFalse(d1["has_explicit_version"])
        self.assertFalse(d2["has_explicit_version"])


if __name__ == "__main__":
    unittest.main()
