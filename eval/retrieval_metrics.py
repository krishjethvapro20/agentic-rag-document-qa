"""Pure retrieval metric functions for the versioned eval corpus."""

import json
import math
from pathlib import Path


def _dedupe(ranked):
    return list(dict.fromkeys(ranked))


def hit_at_k(ranked, relevant, k):
    if not relevant or k <= 0:
        return 0.0
    top = _dedupe(ranked)[:k]
    return 1.0 if any(entry in relevant for entry in top) else 0.0


def recall_at_k(ranked, relevant, k):
    if not relevant or k <= 0:
        return 0.0
    top = set(_dedupe(ranked)[:k])
    return len(relevant & top) / len(relevant)


def mrr(ranked, relevant):
    if not relevant:
        return 0.0
    for rank, entry in enumerate(_dedupe(ranked), start=1):
        if entry in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    if not relevant or k <= 0:
        return 0.0
    top = _dedupe(ranked)[:k]
    dcg = 0.0
    for i, entry in enumerate(top, start=1):
        if entry in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_count = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_count + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def stale_leak(ranked, superseded_map, k):
    if k <= 0:
        return 0.0
    top = _dedupe(ranked)[:k]
    return 1.0 if any(superseded_map.get(entry, False) for entry in top) else 0.0


def build_superseded_map(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    max_by_family = {}
    for entry in manifest:
        version = entry.get("version")
        if entry.get("role") == "versioned" and version is not None:
            family = entry.get("doc_family")
            if family not in max_by_family or version > max_by_family[family]:
                max_by_family[family] = version
    superseded = {}
    for entry in manifest:
        version = entry.get("version")
        if version is None or entry.get("role") != "versioned":
            superseded[(entry.get("file"), version)] = False
        else:
            superseded[(entry.get("file"), version)] = version < max_by_family.get(
                entry.get("doc_family"), version
            )
    return superseded


def aggregate(per_item_values):
    values = list(per_item_values)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0}
    return {"n": n, "mean": float(sum(values) / n)}
