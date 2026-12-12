import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from validate_golden import validate

HOLD = os.path.join(ROOT, "eval", "golden_holdout.json")


def _load(name):
    with open(os.path.join(ROOT, "eval", name), encoding="utf-8") as f:
        return json.load(f)


def test_holdout_is_grounded_in_the_real_corpus():
    errors, summary = validate(HOLD, os.path.join(ROOT, "eval", "corpus"),
                               os.path.join(ROOT, "eval", "corpus_manifest.json"))
    assert errors == [], errors


def test_holdout_does_not_overlap_the_dev_set():
    dev = {x["question"].strip().lower() for x in _load("golden.json")}
    hold = _load("golden_holdout.json")
    assert not [x["id"] for x in hold if x["question"].strip().lower() in dev]
    assert not ({x["id"] for x in hold} & {x["id"] for x in _load("golden.json")})


def test_holdout_covers_all_categories():
    cats = {x["category"] for x in _load("golden_holdout.json")}
    assert {"current_version", "historical_version", "vague_historical", "single_fact", "multi_hop",
            "cross_doc", "unanswerable", "injection_in_doc", "injection_in_question"} <= cats
