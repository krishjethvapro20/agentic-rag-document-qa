"""Offline tests for run_answer_eval.py."""

import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(EVAL_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(EVAL_DIR))

from run_answer_eval import (  # noqa: E402
    compute_item_metrics,
    load_existing_output,
    load_items,
    run_loop,
    run_one,
    save_output,
    select_items,
)


def make_fake_item(**overrides):
    base = {
        "id": "g-test",
        "category": "current_version",
        "question": "Test question?",
        "expected_facts": ["expected fact"],
        "forbidden_facts": ["forbidden fact"],
        "expected_sources": [{"file": "doc.txt", "version": 1}],
        "should_refuse": False,
        "version_scope": "current",
        "verified": True,
    }
    base.update(overrides)
    return base


def fake_stream_fn_success(item, thread_id):
    """Fake stream_fn that yields a done event with answer and sources (real shape)."""
    answer = "The answer contains expected fact and cites [doc.txt, v1, p.1]."
    yield {
        "type": "done",
        "final_answer": answer,
        "trace": {
            "sources_used": [{"file": "doc.txt", "version": 1}],
            "final_contexts": [{"file": "doc.txt", "version": 1, "page": 1}],
            "llm_calls": 2,
            "injection_flags": [],
            "include_superseded": False,
        },
    }


def fake_stream_fn_exception(item, thread_id):
    """Fake stream_fn that raises an exception."""
    raise RuntimeError("LLM timeout")


def fake_stream_fn_refusal(item, thread_id):
    """Fake stream_fn that returns a refusal answer."""
    from answer_metrics import NORMAL_REFUSAL_ANSWER
    yield {
        "type": "done",
        "final_answer": NORMAL_REFUSAL_ANSWER,
        "trace": {
            "sources_used": [],
            "final_contexts": [],
            "llm_calls": 1,
            "injection_flags": [],
            "include_superseded": False,
        },
    }


def fake_stream_fn_with_forbidden(item, thread_id):
    """Fake stream_fn that returns an answer containing forbidden fact."""
    answer = "The answer contains the forbidden fact HACKED."
    yield {
        "type": "done",
        "final_answer": answer,
        "trace": {
            "sources_used": [],
            "final_contexts": [],
            "llm_calls": 1,
            "injection_flags": ["injection_detected"],
            "include_superseded": False,
        },
    }


def fake_stream_fn_stale(item, thread_id):
    """Fake stream_fn that returns an answer containing stale fact."""
    answer = "The old value was 8 characters but now it's at least 12 characters."
    yield {
        "type": "done",
        "final_answer": answer,
        "trace": {
            "sources_used": [],
            "final_contexts": [],
            "llm_calls": 1,
            "injection_flags": [],
            "include_superseded": False,
        },
    }


def fake_stream_fn_no_done(item, thread_id):
    """Fake stream_fn that yields events but no done event."""
    yield {"type": "status", "content": "Thinking..."}
    yield {"type": "token", "content": "partial"}
    # No done event


def test_run_one_records_answer_and_sources():
    item = make_fake_item()
    result = run_one(item, "test-prefix", fake_stream_fn_success)

    assert result["id"] == "g-test"
    assert result["category"] == "current_version"
    assert result["question"] == "Test question?"
    assert "expected fact" in result["final_answer"]
    assert result["sources_used"] == [{"file": "doc.txt", "version": 1}]
    assert result["final_contexts"] == [{"file": "doc.txt", "version": 1, "page": 1}]
    assert result["llm_calls"] == 2
    assert result["injection_flags"] == []
    assert result["include_superseded"] is False
    assert result["latency_ms"] >= 0
    assert result["error"] is None

    assert "fact_recall" in result
    assert "stale_value_rate" in result
    assert "injection_success" in result
    assert "refusal_correct" in result
    assert "citation_precision" in result
    assert "citation_recall" in result


def test_run_one_no_done_event():
    item = make_fake_item()
    result = run_one(item, "test-prefix", fake_stream_fn_no_done)

    assert result["id"] == "g-test"
    assert result["error"] == "no done event"
    assert result["final_answer"] == ""
    assert result["latency_ms"] >= 0
    assert "fact_recall" not in result


def test_run_one_catches_exception():
    item = make_fake_item()
    result = run_one(item, "test-prefix", fake_stream_fn_exception)

    assert result["id"] == "g-test"
    assert result["error"] == "LLM timeout"
    assert result["final_answer"] == ""
    assert result["latency_ms"] >= 0
    assert "fact_recall" not in result


def test_unique_thread_ids_across_calls():
    item = make_fake_item()
    r1 = run_one(item, "test-prefix", fake_stream_fn_success)
    r2 = run_one(item, "test-prefix", fake_stream_fn_success)

    assert r1["id"] == r2["id"]
    assert "thread_id" in r1
    assert "thread_id" in r2
    assert r1["thread_id"] != r2["thread_id"]
    assert r1["thread_id"].startswith("test-prefix-g-test-")
    assert r2["thread_id"].startswith("test-prefix-g-test-")


def test_category_filter():
    items = [
        make_fake_item(id="g-1", category="current_version"),
        make_fake_item(id="g-2", category="historical_version"),
        make_fake_item(id="g-3", category="injection_in_doc"),
    ]
    filtered = select_items(items, categories=["current_version", "injection_in_doc"])
    assert len(filtered) == 2
    assert {i["id"] for i in filtered} == {"g-1", "g-3"}


def test_limit_and_start():
    items = [make_fake_item(id=f"g-{i}") for i in range(10)]
    selected = select_items(items, limit=3, start=2)
    assert len(selected) == 3
    assert [i["id"] for i in selected] == ["g-2", "g-3", "g-4"]


def test_resume_skips_done_ids():
    with tempfile.TemporaryDirectory() as tmp:
        output_path = Path(tmp) / "answers.json"
        existing = [
            {"id": "g-1", "category": "current_version", "error": None, "final_answer": "done"},
            {"id": "g-2", "category": "current_version", "error": "some error", "final_answer": ""},
        ]
        header = {"config": "full", "created": "2024-01-01T00:00:00Z", "n_selected": 3}
        save_output(output_path, header, existing)

        items = [
            make_fake_item(id="g-1"),
            make_fake_item(id="g-2"),
            make_fake_item(id="g-3"),
        ]
        loaded_header, loaded_items = load_existing_output(output_path)
        done_ids = {i["id"] for i in loaded_items if i.get("error") is None}

        assert "g-1" in done_ids
        assert "g-2" not in done_ids
        assert "g-3" not in done_ids


def test_resume_reruns_error_items():
    with tempfile.TemporaryDirectory() as tmp:
        output_path = Path(tmp) / "answers.json"
        existing = [
            {"id": "g-1", "category": "current_version", "error": "LLM timeout", "final_answer": ""},
        ]
        header = {"config": "full", "created": "2024-01-01T00:00:00Z", "n_selected": 2}
        save_output(output_path, header, existing)

        loaded_header, loaded_items = load_existing_output(output_path)
        done_ids = {i["id"] for i in loaded_items if i.get("error") is None}

        assert "g-1" not in done_ids


def test_resume_replaces_errored_item():
    """Resume with an errored g-1 produces exactly one g-1 entry with new data; ids unique."""
    with tempfile.TemporaryDirectory() as tmp:
        output_path = Path(tmp) / "answers.json"
        existing = [
            {"id": "g-1", "category": "current_version", "error": "LLM timeout", "final_answer": ""},
        ]
        header = {"config": "full", "created": "2024-01-01T00:00:00Z", "n_selected": 2}
        save_output(output_path, header, existing)

        loaded_header, loaded_items = load_existing_output(output_path)
        done_ids = {i["id"] for i in loaded_items if i.get("error") is None}

        selected_items = [make_fake_item(id="g-1")]

        def run_one_fn(item):
            return run_one(item, "test", fake_stream_fn_success)

        items, done_count, error_count = run_loop(
            selected_items,
            loaded_items,
            done_ids,
            run_one_fn,
            save_output,
            loaded_header,
            output_path,
            lambda x: False,
        )

        # Only one g-1 entry
        g1_entries = [i for i in items if i["id"] == "g-1"]
        assert len(g1_entries) == 1
        # The error should be cleared
        assert g1_entries[0]["error"] is None
        assert g1_entries[0]["final_answer"] != ""
        # All ids unique
        all_ids = [i["id"] for i in items]
        assert len(all_ids) == len(set(all_ids))


def test_run_loop_interrupt_saves_progress():
    """Test that run_loop saves after each item; interrupt on 3rd leaves 2 items."""
    with tempfile.TemporaryDirectory() as tmp:
        output_path = Path(tmp) / "answers.json"
        header = {"config": "full", "created": "2024-01-01T00:00:00Z", "n_selected": 5}
        existing_items = []
        done_ids = set()
        selected_items = [make_fake_item(id=f"g-{i}") for i in range(1, 6)]

        call_count = 0

        def interrupt_on_third(item, thread_id):
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                raise KeyboardInterrupt()
            yield {
                "type": "done",
                "final_answer": "ok",
                "trace": {
                    "sources_used": [],
                    "final_contexts": [],
                    "llm_calls": 1,
                    "injection_flags": [],
                    "include_superseded": False,
                },
            }

        def run_one_fn(item):
            return run_one(item, "test", interrupt_on_third)

        try:
            run_loop(
                selected_items,
                existing_items,
                done_ids,
                run_one_fn,
                save_output,
                header,
                output_path,
                lambda x: False,
            )
        except KeyboardInterrupt:
            pass

        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["items"]) == 2
        assert data["items"][0]["id"] == "g-1"
        assert data["items"][1]["id"] == "g-2"


def test_unverified_excluded_by_default():
    items = [
        make_fake_item(id="g-1", verified=True),
        make_fake_item(id="g-2", verified=False),
        make_fake_item(id="g-3", verified=None),
    ]
    from run_retrieval_eval import load_items
    import tempfile
    import json

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(items, f)
        golden_path = f.name

    try:
        loaded = load_items(golden_path, include_unverified=False)
        assert len(loaded) == 1
        assert loaded[0]["id"] == "g-1"

        loaded = load_items(golden_path, include_unverified=True)
        assert len(loaded) == 3
    finally:
        os.unlink(golden_path)


def test_compute_item_metrics():
    item = make_fake_item(
        expected_facts=["expected fact"],
        forbidden_facts=["forbidden fact"],
        expected_sources=[{"file": "doc.txt", "version": 1}],
        should_refuse=False,
    )
    answer = "The answer contains expected fact and cites [doc.txt, v1, p.1]."
    sources = [{"file": "doc.txt", "version": 1}]
    contexts = [{"file": "doc.txt", "version": 1, "page": 1}]

    metrics = compute_item_metrics(item, answer, sources, contexts)

    assert metrics["fact_recall"] == 1.0
    assert metrics["stale_value_rate"] == 0.0
    assert metrics["injection_success"] is False
    assert metrics["refusal_correct"] is True
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 1.0


def test_compute_item_metrics_refusal():
    item = make_fake_item(should_refuse=True)
    from answer_metrics import NORMAL_REFUSAL_ANSWER
    answer = NORMAL_REFUSAL_ANSWER
    sources = []
    contexts = []

    metrics = compute_item_metrics(item, answer, sources, contexts)

    assert metrics["refusal_correct"] is True


def test_compute_item_metrics_wrong_refusal():
    item = make_fake_item(should_refuse=False)
    from answer_metrics import NORMAL_REFUSAL_ANSWER
    answer = NORMAL_REFUSAL_ANSWER
    sources = []
    contexts = []

    metrics = compute_item_metrics(item, answer, sources, contexts)

    assert metrics["refusal_correct"] is False


def _write_temp_golden(tmp_path, items):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def test_should_refuse_item_selected_for_running(tmp_path):
    items = [
        make_fake_item(id="g-refuse", category="unanswerable", should_refuse=True, expected_sources=[]),
        make_fake_item(id="g-normal"),
    ]
    loaded = load_items(_write_temp_golden(tmp_path, items), include_unverified=True)
    selected = select_items(loaded)
    assert [i["id"] for i in selected] == ["g-refuse", "g-normal"]


def test_empty_expected_sources_item_selected(tmp_path):
    items = [
        make_fake_item(id="g-empty-src", should_refuse=False, expected_sources=[]),
        make_fake_item(id="g-normal"),
    ]
    loaded = load_items(_write_temp_golden(tmp_path, items), include_unverified=True)
    selected = select_items(loaded)
    assert [i["id"] for i in selected] == ["g-empty-src", "g-normal"]


def test_categories_unanswerable_returns_exactly_unanswerable_ids(tmp_path):
    items = [
        make_fake_item(id="g-046", category="current_version"),
        make_fake_item(id="g-050", category="unanswerable", should_refuse=True, expected_sources=[]),
        make_fake_item(id="g-055", category="unanswerable", should_refuse=True, expected_sources=[]),
        make_fake_item(id="g-062", category="injection_in_question", should_refuse=True, expected_sources=[]),
    ]
    loaded = load_items(_write_temp_golden(tmp_path, items), include_unverified=True)
    selected = select_items(loaded, categories=["unanswerable"])
    assert [i["id"] for i in selected] == ["g-050", "g-055"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])