import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from check_trust_gate import evaluate

STUDY = {"summary": {"auroc_answerable_vs_unanswerable": 0.94,
                     "sweep": [{"threshold": -5.0, "all": {"unanswerable_caught": 10, "unanswerable_total": 13, "correct_lost": 1}}]}}
RUN = {"summary": {"errors": 0, "answerable": {"lost": [], "lost_to_early_refusal": []}}}


def _failed(study, run):
    return [n for n, ok, _ in evaluate(study, run) if not ok]


def test_good_results_pass():
    assert _failed(STUDY, RUN) == []


def test_each_floor_fails_when_broken():
    s = copy.deepcopy(STUDY); s["summary"]["auroc_answerable_vs_unanswerable"] = 0.7
    assert _failed(s, RUN) == ["answerable vs unanswerable AUROC"]
    s = copy.deepcopy(STUDY); s["summary"]["sweep"][0]["all"]["unanswerable_caught"] = 5
    assert _failed(s, RUN) == ["threshold -5 catches unanswerable"]
    s = copy.deepcopy(STUDY); s["summary"]["sweep"][0]["all"]["correct_lost"] = 4
    assert _failed(s, RUN) == ["threshold -5 loses few correct answers"]
    r = copy.deepcopy(RUN); r["summary"]["errors"] = 1
    assert _failed(STUDY, r) == ["flag run has no answer errors"]
    r = copy.deepcopy(RUN); r["summary"]["answerable"]["lost"] = ["g-1"]; r["summary"]["answerable"]["lost_to_early_refusal"] = ["g-1"]
    assert _failed(STUDY, r) == ["early refusal never loses a correct answer"]


def test_a_loss_the_early_refusal_did_not_cause_does_not_fail_the_gate():
    r = copy.deepcopy(RUN); r["summary"]["answerable"]["lost"] = ["g-1"]
    assert _failed(STUDY, r) == []


def test_saved_real_results_pass():
    load = lambda n: json.load(open(os.path.join(ROOT, "eval", "results", n), encoding="utf-8"))
    assert _failed(load("trust_study.json"), load("trust_flag_run.json")) == []
