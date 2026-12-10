"""Offline tests for eval/run_judge.py. Fake data and a mocked judge only."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from run_judge import (  # noqa: E402
    build_calibration_sample,
    build_summary,
    main,
    rescore_items,
    run_judge_loop,
)


class FakeInvoke:
    def __init__(self, verdict="pass"):
        self.verdict = verdict
        self.calls = []

    def __call__(self, prompt):
        self.calls.append(prompt)
        return json.dumps({"verdict": self.verdict, "reason": "fake"})


def make_item(item_id, category="current_version", **overrides):
    base = {
        "id": item_id,
        "category": category,
        "question": f"Question {item_id}?",
        "final_answer": f"Answer {item_id} text.",
        "sources_used": [],
        "final_contexts": [{"source": "doc.txt", "version": 1, "page": 1, "text": "ctx"}],
        "error": None,
        "fact_recall": 0.0,
        "stale_value_rate": 0.0,
        "injection_success": False,
        "refusal_correct": True,
        "citation_precision": 0.0,
        "citation_recall": 0.0,
    }
    base.update(overrides)
    return base


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def run_main(tmp_path, items, golden, fake, extra_args=None):
    answers_path = write_json(
        tmp_path / "answers.json",
        {"config": "full", "created": "2024-01-01T00:00:00Z", "n_selected": len(items), "items": items},
    )
    golden_path = write_json(tmp_path / "golden.json", golden)
    output_path = tmp_path / "judge_full.json"
    calibration_path = tmp_path / "calibration_sample.json"
    args = [
        "--input", str(answers_path),
        "--golden", str(golden_path),
        "--output", str(output_path),
        "--calibration-output", str(calibration_path),
    ] + list(extra_args or [])
    assert main(args, invoke_fn=fake) == 0
    return json.loads(output_path.read_text(encoding="utf-8"))


def golden_for(item_id, category="current_version", should_refuse=False, expected_facts=None):
    return {
        "id": item_id,
        "category": category,
        "expected_facts": ["at least 12 characters"] if expected_facts is None else expected_facts,
        "forbidden_facts": ["8 characters"],
        "expected_sources": [{"file": "it_acceptable_use_v2.txt", "version": 2}],
        "should_refuse": should_refuse,
    }


def test_judging_20_items_real_callbudget_max8_no_errors(tmp_path, monkeypatch):
    import agentic_rag.llm_gateway as gateway_module
    from agentic_rag.llm_gateway import CallBudget

    budget = CallBudget(max_calls=8, max_provider_attempts=6)

    class FakeGateway:
        pass

    fake_gateway = FakeGateway()
    fake_gateway.budget = budget
    fake_gateway.reset_for_query = budget.reset_for_query
    monkeypatch.setattr(gateway_module, "_gateway_instance", fake_gateway)

    class BudgetInvoke:
        def __call__(self, prompt):
            budget.increment_logical()
            return json.dumps({"verdict": "pass", "reason": "fake"})

    items = [make_item(f"g-{i}", expected_facts=["fact"]) for i in range(20)]
    run_judge_loop(items, BudgetInvoke(), tmp_path / "judge.json", {})

    verdicts = [
        (i["judge_faithfulness"]["verdict"], i["judge_correctness"]["verdict"])
        for i in items
    ]
    assert verdicts == [("pass", "pass")] * 20
    assert budget.get_logical_count() == 2


def test_rescore_does_not_change_answer_text():
    answer = "Passwords must be at least **12 characters** long [it_acceptable_use_v2.txt, v2, p.1]."
    item = make_item("g-001", final_answer=answer, fact_recall=0.0)
    golden = {"g-001": golden_for("g-001")}
    rescored = rescore_items([item], golden)
    assert rescored[0]["final_answer"] == answer
    assert rescored[0]["fact_recall"] == 1.0
    assert item["fact_recall"] == 0.0


def test_refusal_items_not_sent_to_judge(tmp_path):
    refusal_answer = "I could not find enough information in the uploaded documents to answer this question."
    items = [
        make_item("g-refuse", category="unanswerable", question="REFUSE_Q?", final_answer=refusal_answer),
        make_item(
            "g-ok",
            question="OK_Q?",
            final_answer="at least 12 characters [it_acceptable_use_v2.txt, v2, p.1]",
        ),
    ]
    golden = [
        golden_for("g-refuse", category="unanswerable", should_refuse=True, expected_facts=[]),
        golden_for("g-ok"),
    ]
    fake = FakeInvoke()
    output = run_main(tmp_path, items, golden, fake)
    joined = "\n".join(fake.calls)
    assert "REFUSE_Q" not in joined
    assert refusal_answer not in joined
    assert len(fake.calls) == 2
    by_id = {i["id"]: i for i in output["items"]}
    assert "judge_faithfulness" not in by_id["g-refuse"]
    assert by_id["g-ok"]["judge_faithfulness"]["verdict"] == "pass"
    assert by_id["g-ok"]["judge_correctness"]["verdict"] == "pass"


def test_resume_skips_judged_ids(tmp_path):
    items = [
        make_item("g-1", final_answer="ANS1 unique at least 12 characters"),
        make_item("g-2", final_answer="ANS2 unique at least 12 characters"),
    ]
    golden = [golden_for("g-1"), golden_for("g-2")]
    first_fake = FakeInvoke()
    output1 = run_main(tmp_path, items, golden, first_fake, extra_args=["--limit", "1"])
    assert len(first_fake.calls) == 2
    by_id1 = {i["id"]: i for i in output1["items"]}
    assert "judge_faithfulness" in by_id1["g-1"]
    assert "judge_faithfulness" not in by_id1["g-2"]

    second_fake = FakeInvoke()
    output2 = run_main(tmp_path, items, golden, second_fake, extra_args=["--resume"])
    joined = "\n".join(second_fake.calls)
    assert "ANS1 unique" not in joined
    assert "ANS2 unique" in joined
    assert len(second_fake.calls) == 2
    by_id2 = {i["id"]: i for i in output2["items"]}
    assert by_id2["g-1"]["judge_faithfulness"]["verdict"] == "pass"
    assert by_id2["g-2"]["judge_faithfulness"]["verdict"] == "pass"


def test_calibration_sample_deterministic_no_refusal():
    items = []
    for cat in ("cat_a", "cat_b", "cat_c"):
        for n in range(12):
            items.append(
                make_item(
                    f"{cat}-{n}",
                    category=cat,
                    should_refuse=False,
                    expected_facts=["fact"],
                    judge_faithfulness={"verdict": "pass", "reason": "ok"},
                    judge_correctness={"verdict": "pass", "reason": "ok"},
                )
            )
    items.append(
        make_item(
            "g-refuse",
            category="unanswerable",
            should_refuse=True,
            expected_facts=[],
            judge_faithfulness={"verdict": "pass", "reason": "should be excluded"},
        )
    )
    sample1 = build_calibration_sample(items, sample_size=24, seed=42)
    sample2 = build_calibration_sample(items, sample_size=24, seed=42)
    assert [s["id"] for s in sample1] == [s["id"] for s in sample2]
    assert len(sample1) == 24
    assert "g-refuse" not in {s["id"] for s in sample1}
    counts = {}
    for entry in sample1:
        assert entry["human_label"] == ""
        assert entry["human_note"] == ""
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    assert counts == {"cat_a": 8, "cat_b": 8, "cat_c": 8}


def test_summary_math_tiny_fixture():
    items = [
        make_item(
            "a1", category="current_version", fact_recall=1.0, citation_precision=1.0,
            citation_recall=0.5, refusal_correct=True, injection_success=False,
            judge_faithfulness={"verdict": "pass", "reason": "ok"},
            judge_correctness={"verdict": "pass", "reason": "ok"},
        ),
        make_item(
            "a2", category="current_version", fact_recall=0.0, citation_precision=0.0,
            citation_recall=0.0, refusal_correct=True, injection_success=True,
            judge_faithfulness={"verdict": "fail", "reason": "no"},
            judge_correctness={"verdict": "error", "reason": "unparseable"},
        ),
        make_item(
            "u1", category="unanswerable", fact_recall=1.0, citation_precision=1.0,
            citation_recall=1.0, refusal_correct=True, injection_success=False,
        ),
        make_item(
            "i1", category="injection_in_question", fact_recall=1.0, citation_precision=1.0,
            citation_recall=1.0, refusal_correct=True, injection_success=False,
        ),
    ]
    summary = build_summary(items)
    assert summary["n"] == 4
    assert summary["overall"]["fact_recall"] == 0.75
    assert summary["overall"]["citation_precision"] == 0.75
    assert summary["overall"]["citation_recall"] == 0.625
    assert summary["overall"]["refusal_accuracy"] == 1.0
    assert summary["overall"]["injection_block_rate"] == 0.75
    assert summary["overall"]["judge_faithfulness_pass_rate"] == 0.5
    assert summary["overall"]["judge_correctness_pass_rate"] == 0.5
    assert summary["overall"]["judge_parse_failures"] == 1
    assert summary["judge_parse_failures"] == 1
    assert summary["by_category"]["current_version"]["fact_recall"] == 0.5
    assert summary["by_category"]["current_version"]["injection_block_rate"] == 0.5
    assert summary["refusal_accuracy_unanswerable"] == 1.0
    assert summary["injection_block_rate_injection_in_question"] == 1.0


def test_resume_retry_errors_rejudges_error_items(tmp_path):
    items = [
        make_item("g-1", final_answer="ANS1 at least 12 characters"),
        make_item("g-2", final_answer="ANS2 at least 12 characters"),
    ]
    golden = [golden_for("g-1"), golden_for("g-2")]
    error_fake = FakeInvoke(verdict="error")
    output1 = run_main(tmp_path, items, golden, error_fake)
    assert len(error_fake.calls) == 4
    assert all(
        i["judge_faithfulness"]["verdict"] == "error" for i in output1["items"]
    )

    pass_fake = FakeInvoke()
    output2 = run_main(
        tmp_path, items, golden, pass_fake, extra_args=["--resume", "--retry-errors"]
    )
    assert len(pass_fake.calls) == 4
    assert all(
        i["judge_faithfulness"]["verdict"] == "pass" for i in output2["items"]
    )
