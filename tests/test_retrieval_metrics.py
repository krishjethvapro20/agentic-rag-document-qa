"""Offline, hand-computed tests for eval/retrieval_metrics.py."""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "eval"))

from retrieval_metrics import (  # noqa: E402
    aggregate,
    build_superseded_map,
    hit_at_k,
    mrr,
    ndcg_at_k,
    recall_at_k,
    stale_leak,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_hit_at_k(self):
        relevant = {("a", 1)}
        ranked = [("b", 1), ("a", 1)]
        self.assertAlmostEqual(hit_at_k(ranked, relevant, 1), 0.0)
        self.assertAlmostEqual(hit_at_k(ranked, relevant, 2), 1.0)

    def test_recall_at_k(self):
        relevant = {("a", 1), ("b", 1)}
        ranked = [("a", 1), ("c", 1), ("a", 1), ("b", 1)]
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 3), 1.0)

    def test_mrr(self):
        ranked = [("x", 1), ("y", 1), ("a", 1)]
        self.assertAlmostEqual(mrr(ranked, {("a", 1)}), 1.0 / 3.0)
        self.assertAlmostEqual(mrr(ranked, {("z", 1)}), 0.0)

    def test_ndcg_at_k(self):
        self.assertAlmostEqual(
            ndcg_at_k([("b", 1), ("a", 1)], {("a", 1)}, 2),
            0.6309297535714574,
            places=10,
        )
        self.assertAlmostEqual(
            ndcg_at_k([("a", 1), ("b", 1)], {("a", 1)}, 2), 1.0, places=10
        )
        self.assertAlmostEqual(
            ndcg_at_k(
                [("a", 1), ("x", 1), ("b", 1)], {("a", 1), ("b", 1)}, 3
            ),
            0.9197207891481876,
            places=10,
        )

    def test_empty_relevant(self):
        ranked = [("a", 1), ("b", 1)]
        empty = set()
        self.assertAlmostEqual(hit_at_k(ranked, empty, 2), 0.0)
        self.assertAlmostEqual(recall_at_k(ranked, empty, 2), 0.0)
        self.assertAlmostEqual(mrr(ranked, empty), 0.0)
        self.assertAlmostEqual(ndcg_at_k(ranked, empty, 2), 0.0)

    def test_stale_leak(self):
        superseded_map = {
            ("leave_policy_v1.txt", 1): True,
            ("leave_policy_v2.txt", 2): False,
        }
        ranked = [("leave_policy_v2.txt", 2), ("leave_policy_v1.txt", 1)]
        self.assertAlmostEqual(stale_leak(ranked, superseded_map, 1), 0.0)
        self.assertAlmostEqual(stale_leak(ranked, superseded_map, 2), 1.0)
        self.assertAlmostEqual(
            stale_leak([("unknown.txt", 9)], superseded_map, 1), 0.0
        )

    def test_build_superseded_map_real_manifest(self):
        superseded = build_superseded_map(
            BASE_DIR / "eval" / "corpus_manifest.json"
        )
        self.assertEqual(superseded[("leave_policy_v1.txt", 1)], True)
        self.assertEqual(superseded[("leave_policy_v2.txt", 2)], False)
        self.assertEqual(superseded[("travel_policy_v1.txt", 1)], True)
        self.assertEqual(superseded[("quantum_computing.pdf", None)], False)

    def test_aggregate(self):
        result = aggregate([1.0, 0.0, 0.5])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 0.5)
        empty = aggregate([])
        self.assertEqual(empty["n"], 0)
        self.assertAlmostEqual(empty["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
