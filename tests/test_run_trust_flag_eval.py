import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from run_trust_flag_eval import evaluate_item, is_correct, is_refusal, summarize  # noqa: E402

REFUSAL = "I could not find enough information in the uploaded documents to answer this question."
UN = {"id": "g-1", "category": "unanswerable", "should_refuse": True, "expected_facts": [], "forbidden_facts": []}
AN = {"id": "g-2", "category": "single_fact", "should_refuse": False, "expected_facts": ["6 hours"], "forbidden_facts": ["8 hours"]}


def _item(gold, before, after, calls=(4, 2), would_refuse=False):
    return evaluate_item(gold, {"final_answer": before, "llm_calls": calls[0]},
                         {"final_answer": after, "llm_calls": calls[1], "trust": {"would_refuse": would_refuse, "top_rerank": -8.0}})


def test_refusal_and_correctness_rules():
    assert is_refusal(REFUSAL) and not is_refusal("The cap is $200.")
    assert is_correct(UN, REFUSAL) and not is_correct(UN, "Smoking is banned.")
    assert is_correct(AN, "Premium economy is allowed over 6 hours.")
    assert not is_correct(AN, REFUSAL)
    assert not is_correct(AN, "It is 6 hours, formerly 8 hours.")


def test_early_refusal_needs_both_the_flag_signal_and_a_refusal():
    assert _item(UN, "I will guess.", REFUSAL, would_refuse=True)["early_refusal"] is True
    assert _item(UN, REFUSAL, REFUSAL, would_refuse=False)["early_refusal"] is False


def test_decision_is_on_only_when_nothing_is_lost_and_enough_are_caught():
    caught = [_item({**UN, "id": f"g-{i}"}, REFUSAL, REFUSAL, calls=(4, 2), would_refuse=True) for i in range(8)]
    good = _item(AN, "6 hours.", "6 hours.")
    s = summarize(caught + [good])
    assert s["decision"] == "on" and s["unanswerable"]["early_refusals"] == 8
    assert s["unanswerable"]["calls_before"] == 32 and s["unanswerable"]["calls_after"] == 16
    lost = _item({**AN, "id": "g-9"}, "6 hours.", REFUSAL)
    s2 = summarize(caught + [good, lost])
    assert s2["decision"] == "off" and s2["answerable"]["lost"] == ["g-9"]
    assert summarize(caught[:7] + [good])["decision"] == "off"


def test_errors_block_the_decision():
    caught = [_item({**UN, "id": f"g-{i}"}, REFUSAL, REFUSAL, would_refuse=True) for i in range(8)]
    broken = _item({**AN, "id": "g-9"}, "6 hours.", "An error occurred while generating")
    assert summarize(caught + [broken])["errors"] == 1
    assert summarize(caught + [broken])["decision"] == "off"


def test_losses_not_caused_by_the_early_refusal_are_reported_separately():
    refused_early = _item({**AN, "id": "g-8"}, "6 hours.", REFUSAL, would_refuse=True)
    other = _item({**AN, "id": "g-9"}, "6 hours.", "I do not know.")
    s = summarize([refused_early, other])["answerable"]
    assert s["lost"] == ["g-8", "g-9"] and s["lost_to_early_refusal"] == ["g-8"]
