import json
from pathlib import Path

from agentic_rag.nodes import detect_historical_query as detect

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = json.loads((ROOT / "eval" / "golden_holdout.json").read_text(encoding="utf-8"))


def _question(item_id):
    return next(x["question"] for x in HOLDOUT if x["id"] == item_id)


def test_the_two_missed_holdout_questions_are_detected():
    for item_id in ("h-012", "h-013"):
        assert detect(_question(item_id)), _question(item_id)


def test_new_phrasings_are_detected():
    for q in ("What was the limit back in 2025?", "What were the rules prior to 2026?",
              "What applied prior to the 2026 revision?", "How many days of leave did staff get back in 2024?"):
        assert detect(q), q


def test_everyday_phrases_with_the_same_words_are_not_flagged():
    for q in ("Submit the form prior to the meeting.", "Who approves claims prior to payment?",
              "I was back in the office on Monday.", "How do I get back in to my account?",
              "Is a report needed prior to approval?", "Please come back in 2 days."):
        assert not detect(q), q


def test_no_current_holdout_question_is_flagged_historical():
    flagged = [x["id"] for x in HOLDOUT if x.get("version_scope") == "current" and detect(x["question"])]
    assert flagged == []
