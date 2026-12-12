import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import agentic_rag.nodes as nodes  # noqa: E402
from agentic_rag.state import AgentState, BatchGradeOutput, SubQueryGrade  # noqa: E402
from agentic_rag.trust import compute_trust, trust_from_parents  # noqa: E402
import trust_study  # noqa: E402


def _parent(pid, score):
    return {"parent_id": pid, "source": "travel_policy_v2.txt", "page": 1, "text": "Premium economy is allowed.",
            "version": 2, "status": "current", "doc_family": "travel_policy", "rerank_score": score,
            "similarity_score": 0.7, "is_relevant": True}


def _result(sq_id, scores):
    return {"sub_query_id": sq_id, "sub_query": "q " + sq_id, "attempt": 0,
            "parents": [_parent(f"{sq_id}-{i}", s) for i, s in enumerate(scores)]}


def _grader_state(results):
    return {"retrieval_results": results, "sub_queries": [r["sub_query"] for r in results], "query": "q",
            "injection_flags": [], "sub_query_results": []}


def _grade(sq_id, sufficient, chunk_ids):
    return BatchGradeOutput(grades=[SubQueryGrade(sub_query_id=sq_id, sufficient=sufficient,
                                                  relevant_chunk_ids=chunk_ids, missing_info="None" if sufficient else "not found")])


def test_levels_follow_the_thresholds():
    assert compute_trust([_result("sq_0", [-6.0, -7.0])])["level"] == "low"
    assert compute_trust([_result("sq_0", [-2.0])])["level"] == "uncertain"
    t = compute_trust([_result("sq_0", [3.0, -9.0])])
    assert t["level"] == "high" and t["top_rerank"] == 3.0 and t["would_refuse"] is False


def test_missing_rerank_scores_mean_unknown_and_never_refuse():
    parents = [dict(_parent("a", None)), dict(_parent("b", None))]
    t = trust_from_parents(parents)
    assert t["level"] == "unknown" and t["would_refuse"] is False and t["top_rerank"] is None


def test_the_best_sub_query_decides():
    mixed = compute_trust([_result("sq_0", [-8.0]), _result("sq_1", [4.0])])
    assert mixed["level"] == "high" and mixed["would_refuse"] is False
    both_low = compute_trust([_result("sq_0", [-8.0]), _result("sq_1", [-6.0])])
    assert both_low["level"] == "low" and both_low["would_refuse"] is True


def test_thresholds_can_be_changed_with_env():
    with patch.dict(os.environ, {"TRUST_REFUSE_BELOW": "-1"}):
        assert compute_trust([_result("sq_0", [-2.0])])["level"] == "low"
    assert compute_trust([_result("sq_0", [-2.0])])["level"] == "uncertain"


def test_low_confidence_skips_the_grader_llm_call_and_goes_to_generate():
    with patch.dict(os.environ, {"LOW_CONFIDENCE_REFUSAL": "true"}), \
         patch.object(nodes, "gateway_invoke", side_effect=AssertionError("the LLM must not be called")):
        update = nodes.grader_node(_grader_state([_result("sq_0", [-8.0, -9.0])]))
    assert update["failed_sub_queries"] == [] and update["coverage"] == 0.0
    assert update["sub_query_results"] and all(not r["sufficient"] for r in update["sub_query_results"])
    assert update["trust"]["would_refuse"] is True
    assert nodes.router_edge({**update, "retry_count": 0}) == "generate"


def test_flag_off_still_calls_the_grader():
    with patch.dict(os.environ, {"LOW_CONFIDENCE_REFUSAL": "false"}), \
         patch.object(nodes, "gateway_invoke", return_value=_grade("sq_0", False, [])) as mock:
        update = nodes.grader_node(_grader_state([_result("sq_0", [-8.0])]))
    assert mock.call_count == 1
    assert update["failed_sub_queries"]


def test_confident_retrieval_is_not_skipped_even_with_the_flag_on():
    with patch.dict(os.environ, {"LOW_CONFIDENCE_REFUSAL": "true"}), \
         patch.object(nodes, "gateway_invoke", return_value=_grade("sq_0", True, ["sq_0-0"])) as mock:
        update = nodes.grader_node(_grader_state([_result("sq_0", [6.0])]))
    assert mock.call_count == 1
    assert update["failed_sub_queries"] == [] and update["coverage"] == 1.0


def test_generate_reports_the_confidence_of_the_chunks_it_used():
    state = {"query": "q", "summary": "", "retrieval_results": [_result("sq_0", [4.2])],
             "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "q", "sufficient": True, "missing_info": "None"}],
             "include_superseded": False, "version_conflicts": []}
    with patch.object(nodes, "gateway_invoke", return_value=SimpleNamespace(content="Yes. [travel_policy_v2.txt, v2, p.1]")):
        out = nodes.generate_node(state)
    assert out["trust"]["level"] == "high" and out["trust"]["top_rerank"] == 4.2


def test_generate_refusal_keeps_the_trust_from_the_grader():
    trust = {"level": "low", "top_rerank": -8.0, "would_refuse": True}
    state = {"query": "q", "summary": "", "retrieval_results": [_result("sq_0", [-8.0])], "trust": trust,
             "sub_query_results": [{"sub_query_id": "sq_0", "sub_query": "q", "sufficient": False, "missing_info": "x"}],
             "include_superseded": False, "version_conflicts": []}
    with patch.object(nodes, "gateway_invoke", side_effect=AssertionError("no LLM call on the refusal path")):
        out = nodes.generate_node(state)
    assert out["insufficient_context"] is True and out["trust"] == trust


def test_state_declares_the_trust_key():
    assert "trust" in AgentState.__annotations__


def test_study_summary_counts_and_sweep():
    rows = [
        {"id": "g-1", "group": "correct", "dataset": "dev", "top_rerank": 5.0},
        {"id": "g-2", "group": "correct", "dataset": "dev", "top_rerank": -6.0},
        {"id": "g-3", "group": "wrong", "dataset": "dev", "top_rerank": 1.0},
        {"id": "g-4", "group": "refuse", "dataset": "dev", "top_rerank": -9.0},
        {"id": "h-1", "group": "refuse", "dataset": "holdout", "top_rerank": 3.0},
    ]
    s = trust_study.summarize(rows)
    # answerable [5, -6, 1] against unanswerable [-9, 3]: 5>-9, -6>-9, 1>-9, 5>3 win; -6<3, 1<3 lose -> 4 of 6
    assert s["auroc_answerable_vs_unanswerable"] == round(4 / 6, 3)
    at5 = next(r for r in s["sweep"] if r["threshold"] == -5.0)
    assert at5["all"] == {"unanswerable_total": 2, "unanswerable_caught": 1, "correct_total": 2, "correct_lost": 1, "wrong_below": 0}
    assert at5["holdout"]["unanswerable_caught"] == 0
    assert s["bands"] == {"low": {"correct": 1, "wrong": 0, "refuse": 1}, "uncertain": {"correct": 0, "wrong": 0, "refuse": 0},
                          "high": {"correct": 1, "wrong": 1, "refuse": 1}}
