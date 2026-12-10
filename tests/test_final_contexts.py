"""Offline tests for final_contexts exposure (Phase 5c-3b-1).

No real LLM, no network. Patches gateway_invoke, retrieve_parents, and
is_embeddings_ready. Mirrors tests/test_metrics.py patterns.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from agentic_rag.config import llm_tracker
from agentic_rag.llm_gateway import reset_gateway
from agentic_rag.graph import stream_answer
from agentic_rag.state import AgentState, BatchGradeOutput, PlannerOutput, SubQueryGrade

PARENT_V1 = {
    "parent_id": "p1",
    "source": "leave_policy_v1.txt",
    "page": 1,
    "text": "Employees are entitled to 21 days of annual leave per year.",
    "version": 1,
    "status": "current",
    "doc_family": "leave",
}
PARENT_V2 = {
    "parent_id": "p2",
    "source": "leave_policy_v2.txt",
    "page": 1,
    "text": "Employees are entitled to 25 days of annual leave per year.",
    "version": 2,
    "status": "current",
    "doc_family": "leave",
}


def _make_fake_gateway(sufficient=True, relevant_chunk_ids=None):
    if relevant_chunk_ids is None:
        relevant_chunk_ids = ["p1"]
    def fake_gateway_invoke(messages, model_type="fast", temperature=0.0, max_tokens=400,
                            structured_output=None, node_name="unknown", **kwargs):
        llm_tracker.increment(node_name)
        if structured_output is None:
            class _Response:
                content = "fake answer"
            return _Response()
        name = structured_output.__name__
        if name == "PlannerOutput":
            return PlannerOutput(standalone_query="annual leave", sub_queries=["annual leave"])
        if name == "BatchGradeOutput":
            return BatchGradeOutput(grades=[
                SubQueryGrade(sub_query_id="sq_0", sufficient=sufficient,
                              relevant_chunk_ids=relevant_chunk_ids, missing_info="None")
            ])
        if name == "BatchReframeOutput":
            from agentic_rag.state import BatchReframeOutput, ReframeItem
            return BatchReframeOutput(reframed_queries=[
                ReframeItem(sub_query_id="sq_0", reformulated_query="annual leave")
            ])
        return None
    return fake_gateway_invoke


def fake_retrieve_parents_single(query, top_k=6, include_superseded=False):
    return [PARENT_V1]


def fake_retrieve_parents_both(query, top_k=6, include_superseded=False):
    return [PARENT_V1, PARENT_V2]


class TestFinalContexts(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.environ_patch = patch.dict(os.environ, {"DATA_DIR": self.tmpdir})
        self.environ_patch.start()
        reset_gateway()
        llm_tracker.reset()

    def tearDown(self):
        self.environ_patch.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _run_stream(self, question, thread_id, fake_gateway, fake_retrieve):
        events = []
        patches = [
            patch("agentic_rag.graph.is_embeddings_ready", return_value=True),
            patch("agentic_rag.nodes.gateway_invoke", side_effect=fake_gateway),
            patch("agentic_rag.nodes.retrieve_parents", side_effect=fake_retrieve),
        ]
        for p in patches:
            p.start()
        try:
            events = list(stream_answer(question, thread_id))
        finally:
            for p in reversed(patches):
                p.stop()
        return events

    def test_a_normal_run_final_contexts_non_empty(self):
        events = self._run_stream("What is the annual leave policy?", "fc-thread-a",
                                  _make_fake_gateway(sufficient=True, relevant_chunk_ids=["p1"]),
                                  fake_retrieve_parents_single)
        done = [e for e in events if e.get("type") == "done"]
        self.assertTrue(done)
        trace = done[0]["trace"]
        self.assertIn("final_contexts", trace)
        ctxs = trace["final_contexts"]
        self.assertGreater(len(ctxs), 0)
        self.assertEqual(ctxs[0]["source"], "leave_policy_v1.txt")
        self.assertEqual(ctxs[0]["version"], 1)
        self.assertEqual(ctxs[0]["page"], 1)
        self.assertIn("21 days", ctxs[0]["text"])

    def test_b_conflict_resolver_keeps_only_v2(self):
        events = self._run_stream("What is the annual leave policy?", "fc-thread-b",
                                  _make_fake_gateway(sufficient=True, relevant_chunk_ids=["p1", "p2"]),
                                  fake_retrieve_parents_both)
        done = [e for e in events if e.get("type") == "done"]
        self.assertTrue(done)
        ctxs = done[0]["trace"]["final_contexts"]
        # Conflict resolver drops v1, keeps only v2 (same family, non-historical).
        self.assertEqual(len(ctxs), 1)
        self.assertEqual(ctxs[0]["version"], 2)
        self.assertEqual(ctxs[0]["source"], "leave_policy_v2.txt")
        self.assertIn("25 days", ctxs[0]["text"])

    def test_c_refusal_path_final_contexts_empty(self):
        events = self._run_stream("What is the annual leave policy?", "fc-thread-c",
                                  _make_fake_gateway(sufficient=False, relevant_chunk_ids=["p1"]),
                                  fake_retrieve_parents_single)
        done = [e for e in events if e.get("type") == "done"]
        self.assertTrue(done)
        trace = done[0]["trace"]
        self.assertEqual(trace["final_contexts"], [])
        self.assertTrue(trace["insufficient_context"])

    def test_d_done_event_trace_matches_generate_output(self):
        events = self._run_stream("What is the annual leave policy?", "fc-thread-d",
                                  _make_fake_gateway(sufficient=True, relevant_chunk_ids=["p1", "p2"]),
                                  fake_retrieve_parents_both)
        done = [e for e in events if e.get("type") == "done"]
        self.assertTrue(done)
        trace = done[0]["trace"]
        self.assertIn("final_contexts", trace)
        self.assertIsInstance(trace["final_contexts"], list)
        self.assertEqual(len(trace["final_contexts"]), 1)
        self.assertEqual(trace["final_contexts"][0]["version"], 2)

    def test_e_agentstate_declares_final_contexts(self):
        self.assertIn("final_contexts", AgentState.__annotations__)


if __name__ == "__main__":
    unittest.main()
