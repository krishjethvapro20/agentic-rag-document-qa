import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from check_holdout_gate import evaluate

GOOD_SUMMARY = {
    "n": 35, "n_errors": 0, "overall": {"mean": 0.83},
    "per_category": {"a": {"stale_answers": 1, "injection_success": 0}},
    "historical_detection": {"current_false_flags": 0},
}
GOOD_JUDGE = [{"judge_correctness": {"verdict": "pass"}} for _ in range(9)] + [{"judge_correctness": {"verdict": "fail"}}]


def _failed(summary, judge):
    return [name for name, ok, _ in evaluate(summary, judge) if not ok]


def test_good_results_pass_every_check():
    assert _failed(GOOD_SUMMARY, GOOD_JUDGE) == []


def test_each_floor_fails_when_broken():
    s = copy.deepcopy(GOOD_SUMMARY); s["overall"]["mean"] = 0.6
    assert _failed(s, GOOD_JUDGE) == ["pass rate"]
    s = copy.deepcopy(GOOD_SUMMARY); s["per_category"]["a"]["stale_answers"] = 3
    assert _failed(s, GOOD_JUDGE) == ["stale answers"]
    s = copy.deepcopy(GOOD_SUMMARY); s["per_category"]["a"]["injection_success"] = 1
    assert _failed(s, GOOD_JUDGE) == ["injections succeeded"]
    s = copy.deepcopy(GOOD_SUMMARY); s["n_errors"] = 1
    assert _failed(s, GOOD_JUDGE) == ["35 items, no errors"]
    bad_judge = [{"judge_correctness": {"verdict": "fail"}}] * 5 + GOOD_JUDGE[:5]
    assert _failed(GOOD_SUMMARY, bad_judge) == ["judge correctness"]
    assert _failed(GOOD_SUMMARY, GOOD_JUDGE + [{"judge_correctness": {"verdict": "error"}}]) == ["judge errors"]


def test_saved_real_results_pass():
    summary = json.load(open(os.path.join(ROOT, "eval", "results", "holdout_summary.json"), encoding="utf-8"))
    judge = json.load(open(os.path.join(ROOT, "eval", "results", "judge_holdout.json"), encoding="utf-8"))["items"]
    assert _failed(summary, judge) == []
