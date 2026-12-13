import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import run_cache_eval as ev  # noqa: E402
import agentic_rag.semantic_cache as sc  # noqa: E402


def _row(kind, hit, stage, sim=0.9, b="q"):
    return {"kind": kind, "a": "a", "b": b, "hit": hit, "stage": stage, "similarity": sim, "verify_calls": 1 if stage in ("hit", "verify_no") else 0}


def test_the_pair_lists_have_twenty_each_and_no_follow_up_words():
    assert len(ev.PARAPHRASES) == 20 and len(ev.NEAR_MISSES) == 20
    for a, b in ev.PARAPHRASES + ev.NEAR_MISSES:
        assert not sc.is_followup(a) and not sc.is_followup(b), (a, b)


def test_a_clean_run_is_kept():
    para = [_row("paraphrase", True, "hit")] * 16 + [_row("paraphrase", False, "threshold")] * 4
    near = [_row("near_miss", False, "numbers")] * 10 + [_row("near_miss", False, "verify_no")] * 10
    s = ev.summarize(para, near, 0.85)
    assert s["decision"] == "keep" and s["false_hits"] == 0 and s["paraphrase_hits"] == 16
    assert s["stopped_by_numbers"] == 10 and s["stopped_by_llm_check"] == 10 and s["embedding_only_false_hits"] == 20


def test_one_false_hit_or_too_few_hits_or_an_error_means_rework():
    para = [_row("paraphrase", True, "hit")] * 20
    near = [_row("near_miss", False, "numbers")] * 19 + [_row("near_miss", True, "hit", b="bad")]
    s = ev.summarize(para, near, 0.85)
    assert s["decision"] == "rework" and s["false_hit_questions"] == ["bad"]
    few = [_row("paraphrase", True, "hit")] * 14 + [_row("paraphrase", False, "verify_no")] * 6
    assert ev.summarize(few, [_row("near_miss", False, "numbers")] * 20, 0.85)["decision"] == "rework"
    err = [_row("paraphrase", True, "hit")] * 19 + [_row("paraphrase", False, "verify_error")]
    assert ev.summarize(err, [_row("near_miss", False, "numbers")] * 20, 0.85)["errors"] == 1


def test_run_pairs_uses_a_fresh_cache_for_every_pair_and_records_the_stage():
    made = []

    def make():
        c = sc.SemanticCache(embed=lambda t: [1.0, 0.0], verify=lambda a, b: True, sim_threshold=0.5)
        made.append(c)
        return c

    rows = ev.run_pairs([("what is the hotel limit per night", "what is the hotel limit each night")], "paraphrase", make)
    assert len(made) == 1 and rows[0]["hit"] and rows[0]["stage"] == "hit" and rows[0]["verify_calls"] == 1
