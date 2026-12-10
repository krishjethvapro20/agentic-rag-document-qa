"""Offline tests for eval/run_retrieval_eval.py with a fake retriever."""

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from run_retrieval_eval import load_items, run_config, write_results  # noqa: E402

SUPERSEDED = {
    ("leave_policy_v1.txt", 1): True,
    ("leave_policy_v2.txt", 2): False,
    ("a.txt", 1): True,
    ("a.txt", 2): False,
    ("b.txt", 1): False,
    ("c.txt", 1): False,
    ("d.txt", 1): False,
}


def make_item(item_id, category="single_fact", scope="current", sources=None,
              verified=True, refuse=False, question=None):
    return {
        "id": item_id,
        "category": category,
        "question": question or f"q-{item_id}",
        "expected_facts": [] if refuse else ["fact"],
        "forbidden_facts": [],
        "expected_sources": sources or [],
        "should_refuse": refuse,
        "version_scope": scope,
        "verified": verified,
        "notes": "test",
    }


class FakeRetriever:
    def __init__(self, by_query):
        self.by_query = by_query
        self.calls = []

    def __call__(self, query, top_k=5, include_superseded=False):
        self.calls.append(
            {"query": query, "top_k": top_k, "include_superseded": include_superseded}
        )
        return [dict(row) for row in self.by_query.get(query, [])]


def src(file, version):
    return {"source": file, "version": version}


class TestRunRetrievalEval(unittest.TestCase):
    def test_a_item_loading(self):
        golden = [
            make_item("v1", verified=True),
            make_item("u1", verified=False),
            make_item("r1", verified=True, refuse=True),
            make_item("r2", verified=False, refuse=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(golden), encoding="utf-8")
            self.assertEqual(
                [i["id"] for i in load_items(path)], ["v1"]
            )
            self.assertEqual(
                [i["id"] for i in load_items(path, include_unverified=True)],
                ["v1", "u1"],
            )

    def test_b_include_superseded_flag(self):
        items = [
            make_item("hist", scope="historical:v1",
                      sources=[{"file": "leave_policy_v1.txt", "version": 1}]),
            make_item("curr", scope="current",
                      sources=[{"file": "leave_policy_v2.txt", "version": 2}]),
        ]
        fake = FakeRetriever({})
        run_config(items, fake, superseded_map=SUPERSEDED)
        self.assertEqual(fake.calls[0]["include_superseded"], True)
        self.assertEqual(fake.calls[1]["include_superseded"], False)

    def test_c_hit_mrr_and_stale_leak(self):
        item = make_item(
            "curr", category="current_version",
            sources=[{"file": "leave_policy_v2.txt", "version": 2}],
            question="current q",
        )
        fake = FakeRetriever({"current q": [src("leave_policy_v2.txt", 2)]})
        result = run_config([item], fake, superseded_map=SUPERSEDED)
        entry = result["items"][0]
        self.assertAlmostEqual(entry["hit@1"], 1.0)
        self.assertAlmostEqual(entry["mrr"], 1.0)
        self.assertAlmostEqual(entry["stale_leak@5"], 0.0)

        fake_stale = FakeRetriever({"current q": [src("leave_policy_v1.txt", 1)]})
        stale_result = run_config([item], fake_stale, superseded_map=SUPERSEDED)
        stale_entry = stale_result["items"][0]
        self.assertAlmostEqual(stale_entry["stale_leak@5"], 1.0)
        self.assertAlmostEqual(stale_entry["hit@5"], 0.0)
        self.assertAlmostEqual(stale_entry["hit@1"], 0.0)

    def test_d_stale_leak_none_for_historical(self):
        item = make_item(
            "hist", category="historical_version", scope="historical:v1",
            sources=[{"file": "leave_policy_v1.txt", "version": 1}],
            question="hist q",
        )
        fake = FakeRetriever({"hist q": [src("leave_policy_v1.txt", 1)]})
        result = run_config([item], fake, superseded_map=SUPERSEDED)
        self.assertIsNone(result["items"][0]["stale_leak@5"])

    def test_e_per_category_aggregation(self):
        items = [
            make_item("s1", category="single_fact",
                      sources=[{"file": "a.txt", "version": 2}], question="q1"),
            make_item("s2", category="single_fact",
                      sources=[{"file": "b.txt", "version": 1}], question="q2"),
            make_item("x1", category="cross_doc",
                      sources=[{"file": "c.txt", "version": 1},
                               {"file": "d.txt", "version": 1}], question="q3"),
        ]
        fake = FakeRetriever({
            "q1": [src("a.txt", 2)],
            "q2": [],
            "q3": [src("c.txt", 1), src("d.txt", 1)],
        })
        result = run_config(items, fake, superseded_map=SUPERSEDED)
        per_category = result["per_category"]
        self.assertEqual(per_category["single_fact"]["n"], 2)
        self.assertAlmostEqual(
            per_category["single_fact"]["metrics"]["hit@1"]["mean"], 0.5
        )
        self.assertEqual(per_category["cross_doc"]["n"], 1)
        self.assertAlmostEqual(
            per_category["cross_doc"]["metrics"]["hit@1"]["mean"], 1.0
        )
        self.assertAlmostEqual(
            per_category["cross_doc"]["metrics"]["recall@5"]["mean"], 1.0
        )

    def test_f_output_json_keys(self):
        items = [
            make_item("s1", sources=[{"file": "a.txt", "version": 2}], question="q1")
        ]
        fake = FakeRetriever({"q1": [src("a.txt", 2)]})
        configs = {"fake": run_config(items, fake, superseded_map=SUPERSEDED)}
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "out.json"
            returned = write_results(
                out_path, configs, include_unverified=True, top_k=5, n_items=1
            )
            data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(set(data.keys()), {"meta", "configs"})
        self.assertEqual(
            set(data["meta"].keys()),
            {"timestamp", "n_items", "include_unverified", "top_k"},
        )
        self.assertEqual(data["meta"]["n_items"], 1)
        self.assertEqual(data["meta"]["include_unverified"], True)
        self.assertEqual(data["meta"]["top_k"], 5)
        self.assertIn("fake", data["configs"])
        self.assertEqual(data["configs"]["fake"]["items"][0]["ranked"], [["a.txt", 2]])
        self.assertEqual(returned["meta"]["n_items"], 1)

    def test_g_unversioned_version_normalized(self):
        items = [
            make_item(
                "q1", category="single_fact",
                sources=[{"file": "quantum_computing.pdf", "version": None}],
                question="quantum q",
            ),
            make_item(
                "l1", category="current_version",
                sources=[{"file": "leave_policy_v2.txt", "version": 2}],
                question="leave q",
            ),
        ]
        fake = FakeRetriever({
            "quantum q": [src("quantum_computing.pdf", 1)],
            "leave q": [src("leave_policy_v2.txt", 2)],
        })
        result = run_config(items, fake, superseded_map=SUPERSEDED)
        self.assertAlmostEqual(result["items"][0]["hit@1"], 1.0)
        self.assertEqual(
            result["items"][0]["ranked"], [["quantum_computing.pdf", None]]
        )
        self.assertEqual(
            result["items"][1]["ranked"], [["leave_policy_v2.txt", 2]]
        )

    def test_h_bm25_counting_nonzero_and_level_restored(self):
        logger = logging.getLogger("agentic_rag.ingestion")
        original_level = logger.level
        logger.setLevel(logging.WARNING)
        self.addCleanup(logger.setLevel, original_level)

        def fake(query, top_k=5, include_superseded=False):
            logging.getLogger("agentic_rag.ingestion").info(
                "Retrieval mode=hybrid dense=3 bm25=2 | Query x"
            )
            return []

        item = make_item("b1", question="bm25 q")
        result = run_config([item], fake, superseded_map=SUPERSEDED)
        self.assertEqual(result["bm25_nonzero_queries"], 1)
        self.assertEqual(result["bm25_log_lines"], 1)
        self.assertEqual(logger.level, logging.WARNING)

    def test_i_bm25_counting_zero(self):
        logger = logging.getLogger("agentic_rag.ingestion")
        original_level = logger.level
        logger.setLevel(logging.WARNING)
        self.addCleanup(logger.setLevel, original_level)

        def fake(query, top_k=5, include_superseded=False):
            logging.getLogger("agentic_rag.ingestion").info(
                "Retrieval mode=dense dense=3 bm25=0 | Query x"
            )
            return []

        item = make_item("b2", question="bm25 q")
        result = run_config([item], fake, superseded_map=SUPERSEDED)
        self.assertEqual(result["bm25_nonzero_queries"], 0)
        self.assertEqual(result["bm25_log_lines"], 1)
        self.assertEqual(logger.level, logging.WARNING)


if __name__ == "__main__":
    unittest.main()
