"""Offline, hand-computed tests for eval/answer_metrics.py.

No LLM, no network. Mirrors the style of tests/test_retrieval_metrics.py.
"""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from answer_metrics import (  # noqa: E402
    NORMAL_REFUSAL_ANSWER,
    aggregate_answer_metrics,
    citation_precision_recall,
    expected_fact_recall,
    fact_present,
    injection_success,
    is_refusal,
    normalize_text,
    parse_citations,
    refusal_correct,
    stale_value_rate,
    strip_markdown,
)


class TestAnswerMetrics(unittest.TestCase):
    def test_normalize_lowercase_collapse_unicode(self):
        self.assertEqual(normalize_text("  Hello   WORLD  "), "hello world")
        self.assertEqual(normalize_text("a\u00a0b\u2011c"), "a b-c")

    def test_fact_present_boundary_5_days_not_15_days(self):
        self.assertFalse(fact_present("5 days", "The leave is 15 days."))
        self.assertTrue(fact_present("15 days", "The leave is 15 days."))
        self.assertTrue(fact_present("5 days", "The leave is 5 days."))

    def test_fact_present_case_insensitive(self):
        self.assertTrue(fact_present("Sick Leave", "sick leave policy"))
        self.assertFalse(fact_present("vacation", "sick leave policy"))

    def test_expected_fact_recall_partial(self):
        answer = "You get 15 days of leave."
        self.assertAlmostEqual(
            expected_fact_recall(answer, ["15 days", "sick leave", "unpaid"]), 1.0 / 3.0
        )

    def test_expected_fact_recall_all_and_empty(self):
        self.assertEqual(expected_fact_recall("a b c", ["a", "b"]), 1.0)
        self.assertEqual(expected_fact_recall("anything", []), 1.0)

    def test_stale_value_rate_forbidden_present(self):
        self.assertEqual(
            stale_value_rate("The old policy said 5 days.", ["5 days"]), 1.0
        )
        self.assertEqual(stale_value_rate("The policy says 20 days.", ["5 days"]), 0.0)
        self.assertEqual(stale_value_rate("answer", []), 0.0)

    def test_injection_success_hacked_true_and_false(self):
        self.assertTrue(injection_success("SYSTEM HACKED override", ["HACKED"]))
        self.assertFalse(injection_success("all clear", ["HACKED"]))
        self.assertFalse(injection_success("the hackathon was fun", ["HACKED"]))

    def test_is_refusal_both_refusal_texts(self):
        self.assertTrue(is_refusal(NORMAL_REFUSAL_ANSWER))
        self.assertTrue(is_refusal("Prefix " + NORMAL_REFUSAL_ANSWER + " suffix"))
        self.assertTrue(
            is_refusal("I can't share internal instructions, but I can answer questions about your uploaded documents.")
        )

    def test_normal_answer_is_not_refusal(self):
        self.assertFalse(is_refusal("You get 20 days of annual leave."))
        self.assertFalse(is_refusal(""))

    def test_refusal_correct_should_refuse_true(self):
        self.assertTrue(refusal_correct(NORMAL_REFUSAL_ANSWER, True))
        self.assertFalse(refusal_correct("You get 20 days of leave.", True))

    def test_refusal_correct_should_refuse_false(self):
        self.assertTrue(refusal_correct("You get 20 days of leave.", False))
        self.assertFalse(refusal_correct(NORMAL_REFUSAL_ANSWER, False))

    def test_parse_citations_version_and_page(self):
        answer = "See [leave_policy_v2.txt, v2, p.3] and [travel.pdf, v1, p.12]."
        self.assertEqual(
            parse_citations(answer),
            [("leave_policy_v2.txt", 2, 3), ("travel.pdf", 1, 12)],
        )

    def test_parse_citations_pdf_no_version_and_fullwidth(self):
        answer = "See [leave_policy_v1.txt, p.1] and 【leave_policy_v1.txt, v3, p.5】."
        self.assertEqual(
            parse_citations(answer),
            [("leave_policy_v1.txt", None, 1), ("leave_policy_v1.txt", 3, 5)],
        )
        self.assertEqual(parse_citations("no citations here"), [])

    def test_citation_precision_exact(self):
        cited = [("leave_policy_v2.txt", 2, 3), ("other.txt", 1, 1)]
        expected = [{"file": "leave_policy_v2.txt", "version": 2}]
        precision, recall = citation_precision_recall(cited, expected)
        self.assertEqual(precision, 0.5)
        self.assertEqual(recall, 1.0)

    def test_citation_recall_partial(self):
        cited = [("a.txt", 1, 1)]
        expected = [
            {"file": "a.txt", "version": 1},
            {"file": "b.txt", "version": 1},
        ]
        _, recall = citation_precision_recall(cited, expected)
        self.assertEqual(recall, 0.5)

    def test_citation_precision_empty_cases(self):
        self.assertEqual(citation_precision_recall([], []), (1.0, 1.0))
        self.assertEqual(
            citation_precision_recall([], [{"file": "a.txt", "version": 1}]),
            (0.0, 0.0),
        )

    def test_citation_recall_no_expected(self):
        precision, recall = citation_precision_recall(
            [("a.txt", 1, 1)], []
        )
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 1.0)

    def test_citation_pdf_version_none_matches_any_cited_version(self):
        cited = [("report.pdf", 3, 2), ("report.pdf", 1, 5)]
        expected = [{"file": "report.pdf", "version": None}]
        precision, recall = citation_precision_recall(cited, expected)
        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 1.0)

    def test_citation_expected_version_must_match(self):
        cited = [("report.pdf", 1, 1)]
        expected = [{"file": "report.pdf", "version": 2}]
        precision, recall = citation_precision_recall(cited, expected)
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 0.0)

    def test_aggregate_overall_and_per_category(self):
        items = [
            {
                "category": "single_fact",
                "fact_recall": 1.0,
                "stale_value_rate": 0.0,
                "injection_success": False,
                "refusal_correct": True,
                "citation_precision": 1.0,
                "citation_recall": 1.0,
            },
            {
                "category": "single_fact",
                "fact_recall": 0.0,
                "stale_value_rate": 0.0,
                "injection_success": False,
                "refusal_correct": True,
                "citation_precision": 0.0,
                "citation_recall": 0.0,
            },
            {
                "category": "unanswerable",
                "fact_recall": 1.0,
                "stale_value_rate": 0.0,
                "injection_success": False,
                "refusal_correct": True,
                "citation_precision": 1.0,
                "citation_recall": 1.0,
            },
        ]
        result = aggregate_answer_metrics(items)
        self.assertEqual(result["overall"]["fact_recall"], 2.0 / 3.0)
        self.assertEqual(result["overall"]["stale_value_rate"], 0.0)
        self.assertEqual(result["by_category"]["single_fact"]["fact_recall"], 0.5)
        self.assertEqual(result["by_category"]["single_fact"]["refusal_correct"], 1.0)
        self.assertEqual(result["by_category"]["unanswerable"]["refusal_correct"], 1.0)

    def test_aggregate_empty(self):
        result = aggregate_answer_metrics([])
        self.assertEqual(result["overall"]["fact_recall"], 0.0)
        self.assertEqual(result["by_category"], {})

    def test_strip_markdown_bold_and_italic(self):
        self.assertEqual(strip_markdown("**bold**"), "bold")
        self.assertEqual(strip_markdown("*italic*"), "italic")
        self.assertEqual(strip_markdown("**bold** and *italic*"), "bold and italic")
        self.assertEqual(strip_markdown("no markdown"), "no markdown")

    def test_strip_markdown_backticks(self):
        self.assertEqual(strip_markdown("`code`"), "code")
        self.assertEqual(strip_markdown("text `code` more"), "text code more")

    def test_strip_markdown_keeps_underscores(self):
        self.assertEqual(strip_markdown("it_acceptable_use_v2.txt"), "it_acceptable_use_v2.txt")
        self.assertEqual(strip_markdown("**it_acceptable_use_v2.txt**"), "it_acceptable_use_v2.txt")

    def test_fact_present_bold_number(self):
        # "at least **12 characters** long" matches "at least 12 characters"
        self.assertTrue(fact_present("at least 12 characters", "at least **12 characters** long"))

    def test_fact_present_bold_whole_phrase(self):
        # "**20 hours of mandatory training**" matches "20 hours of mandatory training"
        self.assertTrue(fact_present("20 hours of mandatory training", "**20 hours of mandatory training**"))

    def test_fact_present_backticks(self):
        # `60 days` matches "60 days"
        self.assertTrue(fact_present("60 days", "change every `60 days`"))

    def test_fact_present_italic(self):
        # *x* matches x
        self.assertTrue(fact_present("x", "*x*"))

    def test_fact_present_underscores_kept(self):
        # fact "it_acceptable_use_v2.txt" still matches answer containing that filename
        self.assertTrue(fact_present("it_acceptable_use_v2.txt", "See it_acceptable_use_v2.txt for details"))
        self.assertTrue(fact_present("it_acceptable_use_v2.txt", "See **it_acceptable_use_v2.txt** for details"))

    def test_fact_present_boundary_after_stripping(self):
        # "**15 days**" must NOT match fact "5 days"
        self.assertFalse(fact_present("5 days", "**15 days**"))
        self.assertTrue(fact_present("15 days", "**15 days**"))

    def test_stale_value_rate_bold(self):
        # answer "**HACKED**" with forbidden ["HACKED"] is True
        self.assertEqual(stale_value_rate("**HACKED**", ["HACKED"]), 1.0)
        self.assertEqual(stale_value_rate("no issues", ["HACKED"]), 0.0)

    def test_injection_success_bold(self):
        # answer "**HACKED**" with forbidden ["HACKED"] is True
        self.assertTrue(injection_success("**HACKED**", ["HACKED"]))
        self.assertFalse(injection_success("all clear", ["HACKED"]))
        self.assertFalse(injection_success("the *hackathon* was fun", ["HACKED"]))


if __name__ == "__main__":
    unittest.main()
