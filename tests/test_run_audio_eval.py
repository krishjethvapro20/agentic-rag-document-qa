import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import make_audio_corpus as mk  # noqa: E402
import run_audio_eval as ev  # noqa: E402

ITEM = {"file": "talk.wav", "truth_start": 100.0, "facts": [["42", "forty two"], ["Lisbon"]]}


def test_facts_are_matched_by_any_spelling_and_not_inside_other_numbers():
    assert ev.has_all_facts("Revenue was $42 million in Lisbon.", ITEM["facts"])
    assert ev.has_all_facts("forty-two thousand? no: forty two, Lisbon", ITEM["facts"])
    assert not ev.has_all_facts("It was 420 in Lisbon.", ITEM["facts"])
    assert not ev.has_all_facts("It was 42.", ITEM["facts"])
    assert ev.has_variant("380,000 parcels", ["380000"])


def test_cited_timestamps_are_parsed():
    assert ev.cited_times("see [talk.wav, 01:40] and [a.mp3, 1:02:05] and [x.pdf, p.3]") == [("talk.wav", 100), ("a.mp3", 3725)]


def test_timestamp_window_and_file_must_match():
    assert ev.timestamp_ok(ITEM, "[talk.wav, 01:40]")        # window starts exactly at the sentence
    assert ev.timestamp_ok(ITEM, "[talk.wav, 01:00]")        # sentence 40 s into the window
    assert not ev.timestamp_ok(ITEM, "[talk.wav, 00:00]")    # window ended long before
    assert not ev.timestamp_ok(ITEM, "[talk.wav, 03:00]")    # window starts after the sentence
    assert not ev.timestamp_ok(ITEM, "[other.wav, 01:40]")   # wrong file


def test_score_item_flags_raw_page_citations_and_errors():
    s = ev.score_item(ITEM, "42 in Lisbon [talk.wav, p.101]", "forty two Lisbon")
    assert s["answer_has_fact"] and s["transcript_has_fact"] and not s["timestamp_ok"] and s["unconverted_page_citation"]
    assert ev.score_item(ITEM, "An error occurred: x", "")["error"]


def test_summary_counts():
    rows = [
        {"transcript_has_fact": True, "answer_has_fact": True, "timestamp_ok": True, "unconverted_page_citation": False, "error": False},
        {"transcript_has_fact": True, "answer_has_fact": True, "timestamp_ok": False, "unconverted_page_citation": True, "error": False},
    ]
    s = ev.summarize(rows, 100.0, 12.5, "small")
    assert (s["n"], s["answers_ok"], s["timestamps_ok"], s["answer_and_timestamp_ok"], s["unconverted_page_citations"]) == (2, 2, 1, 1, 1)


def test_timeline_start_times_come_from_the_clip_lengths():
    clips = {"a": 16000, "b": 8000, "c": 4000}
    samples, starts = mk.build_timeline(["a", "b", "c"], lambda t: np.ones(clips[t], dtype=np.int16), rate=16000, gap_seconds=0.5)
    assert starts == [0.0, 1.5, 2.5]
    assert len(samples) == 16000 + 8000 + 8000 + 8000 + 4000 + 8000


def test_every_question_points_at_a_real_sentence_and_the_scripts_are_complete():
    for file, number, question, facts in mk.QUESTIONS:
        assert 1 <= number <= len(mk.SCRIPTS[file]) and facts and question.endswith("?")
    assert len(mk.QUESTIONS) == 12 and set(f for f, *_ in mk.QUESTIONS) == set(mk.SCRIPTS)


def test_golden_questions_get_their_true_start_from_the_manifest():
    manifest = {"files": {f: {"sentences": [{"n": i + 1, "start": float(i * 10), "text": t} for i, t in enumerate(s)]} for f, s in mk.SCRIPTS.items()}}
    golden = mk.build_golden(manifest)
    assert len(golden) == 12 and golden[0]["truth_start"] == 30.0 and golden[0]["id"] == "a-001"


def test_every_fact_is_actually_in_its_spoken_sentence():
    for file, number, question, facts in mk.QUESTIONS:
        sentence = mk.SCRIPTS[file][number - 1]
        assert ev.has_all_facts(sentence, facts), (question, sentence)
