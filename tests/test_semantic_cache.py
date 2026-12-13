import hashlib

import pytest

import agentic_rag.graph as graph
import agentic_rag.semantic_cache as sc

GOOD_TRACE = {"sources_used": ["a.txt (p.1)"], "insufficient_context": False, "injection_flags": [], "llm_calls": 3}


def _vec(text):
    """Questions that share all words get the same vector; each unique word adds a direction."""
    words = sorted(set(text.lower().replace("?", "").split()))
    v = [0.0] * 64
    for w in words:
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
    return v


def _cache(verify=None, thr=0.8):
    calls = []

    def fake_verify(a, b):
        calls.append((a, b))
        return True if verify is None else verify(a, b)

    return sc.SemanticCache(embed=_vec, verify=fake_verify, sim_threshold=thr), calls


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("SEMANTIC_CACHE", raising=False)
    assert sc.is_enabled() is False
    monkeypatch.setenv("SEMANTIC_CACHE", "true")
    assert sc.is_enabled() is True


def test_a_close_paraphrase_that_the_check_confirms_is_a_hit():
    c, calls = _cache()
    assert c.store("what is the hotel limit per night", "s1", "200 dollars", GOOD_TRACE)
    d = c.decide("what is the hotel limit per night please", "s1")
    assert d["hit"] and d["stage"] == "hit" and d["verify_calls"] == 1 and d["entry"]["final_answer"] == "200 dollars"
    assert len(calls) == 1


def test_the_llm_check_saying_no_is_a_miss():
    c, calls = _cache(verify=lambda a, b: False)
    c.store("what is the hotel limit per night", "s1", "200", GOOD_TRACE)
    d = c.decide("what is the hotel limit per night please", "s1")
    assert not d["hit"] and d["stage"] == "verify_no" and len(calls) == 1


def test_an_llm_check_that_crashes_is_a_miss():
    def boom(a, b):
        raise RuntimeError("quota")
    c, _ = _cache(verify=boom)
    c.store("what is the hotel limit per night", "s1", "200", GOOD_TRACE)
    assert c.decide("what is the hotel limit per night please", "s1")["stage"] == "verify_error"


def test_a_different_question_is_rejected_before_the_llm_is_asked():
    c, calls = _cache()
    c.store("what is the hotel limit per night", "s1", "200", GOOD_TRACE)
    d = c.decide("how many vacation days do I get", "s1")
    assert not d["hit"] and d["stage"] == "threshold" and calls == []


def test_different_numbers_never_hit_and_cost_no_llm_call():
    c, calls = _cache(thr=0.5)
    c.store("how many standing desks are on floor 2", "s1", "14", GOOD_TRACE)
    d = c.decide("how many standing desks are on floor 3", "s1")
    assert not d["hit"] and d["stage"] == "numbers" and calls == []


def test_same_numbers_with_different_formatting_still_match():
    assert sc.numbers_in("limit is $1,200.50") == sc.numbers_in("limit is 1200.50 dollars")


def test_historical_and_current_questions_never_share_an_answer():
    c, calls = _cache(thr=0.5)
    c.store("what is the leave policy for managers", "s1", "20 days", GOOD_TRACE)
    d = c.decide("what is the leave policy for managers in the previous version", "s1")
    assert not d["hit"] and d["stage"] == "historical" and calls == []


def test_a_changed_corpus_scope_empties_the_cache_for_that_question():
    c, calls = _cache()
    c.store("what is the hotel limit per night", "s1", "200", GOOD_TRACE)
    d = c.decide("what is the hotel limit per night", "s2")
    assert not d["hit"] and d["stage"] == "scope" and calls == []


def test_follow_up_questions_are_never_cached_or_served():
    c, _ = _cache()
    assert not c.store("and what about it", "s1", "x", GOOD_TRACE)
    c.store("what is the hotel limit per night", "s1", "200", GOOD_TRACE)
    assert c.decide("what about those", "s1")["stage"] == "followup"


@pytest.mark.parametrize("answer,trace", [
    ("An error occurred: boom", GOOD_TRACE),
    ("I could not find enough information in the documents.", GOOD_TRACE),
    (sc.GUARD_REFUSAL, GOOD_TRACE),
    ("", GOOD_TRACE),
    ("200 dollars", {**GOOD_TRACE, "insufficient_context": True}),
    ("200 dollars", {**GOOD_TRACE, "injection_flags": ["x"]}),
    ("200 dollars", {**GOOD_TRACE, "sources_used": []}),
])
def test_bad_answers_are_not_stored(answer, trace):
    c, _ = _cache()
    assert not c.store("what is the hotel limit per night", "s1", answer, trace)
    assert len(c) == 0


def test_storing_the_same_question_twice_keeps_one_entry_and_the_limit_holds():
    c = sc.SemanticCache(embed=_vec, verify=lambda a, b: True, sim_threshold=0.8, limit=2)
    c.store("alpha question one", "s", "a", GOOD_TRACE)
    c.store("alpha question one", "s", "b", GOOD_TRACE)
    assert len(c) == 1
    c.store("beta question two", "s", "c", GOOD_TRACE)
    c.store("gamma question three", "s", "d", GOOD_TRACE)
    assert len(c) == 2


def test_an_embedding_error_is_a_miss_not_a_crash():
    def bad(_):
        raise RuntimeError("not ready")
    c = sc.SemanticCache(embed=bad, verify=lambda a, b: True)
    assert c.store("q", "s", "a", GOOD_TRACE) is False
    c2, _ = _cache()
    c2.store("what is the hotel limit per night", "s", "a", GOOD_TRACE)
    c2._embed = bad
    assert c2.decide("what is the hotel limit per night", "s")["stage"] == "error"


def test_verify_prompt_mentions_what_must_match():
    for word in ("number", "version", "minimum", "YES", "NO"):
        assert word in sc.VERIFY_PROMPT


# ---- wiring in graph.stream_answer ----

def _run(question):
    return list(graph.stream_answer(question, "t"))


def _wire(monkeypatch, calls):
    monkeypatch.setenv("SEMANTIC_CACHE", "true")
    monkeypatch.setattr(sc, "_CACHE", sc.SemanticCache(embed=_vec, verify=lambda a, b: True, sim_threshold=0.8))
    monkeypatch.setattr(sc, "corpus_fingerprint", lambda: "scope-1")

    def fake_uncached(question, thread_id):
        calls.append(question)
        yield {"type": "status", "content": "Thinking..."}
        yield {"type": "done", "final_answer": "ANSWER for " + question, "trace": {**GOOD_TRACE}}

    monkeypatch.setattr(graph, "_stream_answer_uncached", fake_uncached)


def test_flag_off_is_exactly_the_uncached_pipeline(monkeypatch):
    monkeypatch.delenv("SEMANTIC_CACHE", raising=False)
    calls = []

    def fake_uncached(question, thread_id):
        calls.append(question)
        yield {"type": "done", "final_answer": "A", "trace": {}}

    monkeypatch.setattr(graph, "_stream_answer_uncached", fake_uncached)
    monkeypatch.setattr(sc, "get_cache", lambda: (_ for _ in ()).throw(AssertionError("cache must not be touched")))
    events = _run("anything at all")
    assert calls == ["anything at all"] and events == [{"type": "done", "final_answer": "A", "trace": {}}]


def test_second_similar_question_is_served_without_the_pipeline(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    first = _run("what is the hotel limit per night")
    assert calls == ["what is the hotel limit per night"] and first[-1]["trace"]["semantic_cache"]["hit"] is False
    second = _run("what is the hotel limit per night please")
    assert calls == ["what is the hotel limit per night"], "pipeline must not run again"
    done = second[-1]
    assert done["type"] == "done" and done["final_answer"] == "ANSWER for what is the hotel limit per night"
    assert done["trace"]["semantic_cache"]["hit"] is True and done["trace"]["llm_calls"] == 1


def test_a_corpus_change_between_calls_forces_a_fresh_answer(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    _run("what is the hotel limit per night")
    monkeypatch.setattr(sc, "corpus_fingerprint", lambda: "scope-2")
    _run("what is the hotel limit per night")
    assert len(calls) == 2


def test_unreadable_corpus_means_no_caching(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    monkeypatch.setattr(sc, "corpus_fingerprint", lambda: None)
    _run("what is the hotel limit per night")
    _run("what is the hotel limit per night")
    assert len(calls) == 2 and len(sc.get_cache()) == 0


def test_the_it_department_is_not_a_pronoun_but_a_real_pronoun_is():
    assert not sc.is_followup("What is the response SLA for Cobalt IT Supplies?")
    assert sc.is_followup("what is its limit") and sc.is_followup("It is how much?") and sc.is_followup("and for managers")


def test_default_verify_sends_json_serialisable_dict_messages_and_reads_yes_no(monkeypatch):
    import json
    from types import SimpleNamespace

    import agentic_rag.nodes as nodes

    seen = {"reply": "YES"}

    def fake(messages, **kwargs):
        json.dumps(messages, sort_keys=True)  # the real gateway builds its cache key exactly like this
        seen["messages"], seen["kwargs"] = messages, kwargs
        return SimpleNamespace(content=seen["reply"])

    monkeypatch.setattr(nodes, "gateway_invoke", fake)
    assert sc._default_verify("new question", "old question") is True
    assert seen["messages"][0]["role"] == "human"
    assert "Question A: old question" in seen["messages"][0]["content"] and "Question B: new question" in seen["messages"][0]["content"]
    assert seen["kwargs"]["node_name"] == "cache_verify"
    for reply, expected in (("NO", False), ("No, they differ.", False), ("", False), ("yes", True)):
        seen["reply"] = reply
        assert sc._default_verify("new question", "old question") is expected
