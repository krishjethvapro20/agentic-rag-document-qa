import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from run_tables_eval import score_item, summarize  # noqa: E402

ITEM = {"expected_facts": ["14"], "wrong_values": ["22"], "expected_sources": [{"file": "office_inventory.csv", "version": None}]}


def test_right_value_from_the_right_file_passes():
    r = score_item(ITEM, "There are 14 standing desks on Floor 2.", ["office_inventory.csv (p.1)"])
    assert r["passed"] and r["source_ok"] and r["wrong_hits"] == []


def test_value_from_the_neighbouring_row_fails():
    r = score_item(ITEM, "There are 14 on Floor 2 and 22 on Floor 3.", ["office_inventory.csv (p.1)"])
    assert not r["passed"] and r["wrong_hits"] == ["22"]


def test_missing_value_fails_and_wrong_source_is_flagged():
    r = score_item(ITEM, "I could not find that.", ["leave_policy_v2.txt (p.1)"])
    assert not r["passed"] and not r["source_ok"]


def test_decimal_values_are_not_matched_inside_longer_numbers():
    item = {"expected_facts": ["4.45"], "wrong_values": ["4"], "expected_sources": []}
    assert score_item(item, "The rate is $4.45 per kg.", [])["passed"]


def test_summary_counts_by_format():
    results = [
        {"passed": True, "source_ok": True, "wrong_hits": [], "expected_sources": [{"file": "a.csv"}]},
        {"passed": False, "source_ok": True, "wrong_hits": ["x"], "expected_sources": [{"file": "b.pdf"}]},
    ]
    s = summarize(results)
    assert s["n"] == 2 and s["passed"] == 1 and s["wrong_value_answers"] == 1
    assert s["by_format"] == {"csv": {"n": 1, "passed": 1}, "pdf": {"n": 1, "passed": 0}}
