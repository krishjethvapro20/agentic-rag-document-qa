import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from check_tables_gate import evaluate

GOOD = {
    "summary": {"n": 12, "passed": 12, "source_ok": 12, "wrong_value_answers": 0},
    "items": [{"answer": "ok"} for _ in range(12)],
}


def _failed(results):
    return [name for name, ok, _ in evaluate(results) if not ok]


def test_good_results_pass():
    assert _failed(GOOD) == []


def test_each_floor_fails_when_broken():
    r = copy.deepcopy(GOOD); r["summary"]["passed"] = 9
    assert _failed(r) == ["answers passed"]
    r = copy.deepcopy(GOOD); r["summary"]["source_ok"] = 9
    assert _failed(r) == ["answers cite the right file"]
    r = copy.deepcopy(GOOD); r["summary"]["wrong_value_answers"] = 1
    assert _failed(r) == ["values from a neighbouring row or sheet"]
    r = copy.deepcopy(GOOD); r["items"][0]["answer"] = "An error occurred while generating"
    assert _failed(r) == ["no answer errors"]
    r = copy.deepcopy(GOOD); r["items"] = r["items"][:11]; r["summary"]["n"] = 11
    assert "12 table questions answered" in _failed(r)


def test_saved_real_results_pass():
    data = json.load(open(os.path.join(ROOT, "eval", "results", "tables_on.json"), encoding="utf-8"))
    assert _failed(data) == []
