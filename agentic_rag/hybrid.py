"""Hybrid retrieval helpers: BM25 over Qdrant child payloads + Reciprocal Rank Fusion."""

import re
import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi
from qdrant_client.http import models

from agentic_rag.config import QDRANT_COLLECTION_NAME, is_versioning_enabled

logger = logging.getLogger("agentic_rag.hybrid")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    rank_lists: Sequence[Sequence[str]], k: int = 60, top_n: Optional[int] = None
) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = {}
    for rank_list in rank_lists:
        for rank, item_id in enumerate(rank_list, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if top_n is not None:
        fused = fused[:top_n]
    return fused


_corpus_version = 0
_corpus_lock = threading.Lock()


def get_corpus_version() -> int:
    with _corpus_lock:
        return _corpus_version


def bump_corpus_version() -> int:
    global _corpus_version
    with _corpus_lock:
        _corpus_version += 1
        return _corpus_version


class BM25Index:
    def __init__(
        self,
        child_ids: List[str],
        parent_by_child: Dict[str, str],
        tokenized_corpus: List[List[str]],
        text_by_child: Optional[Dict[str, str]] = None,
    ):
        self.child_ids = child_ids
        self.parent_by_child = parent_by_child
        self.text_by_child = text_by_child or {}
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def search(self, query: str, top_n: int) -> List[str]:
        if self._bm25 is None or top_n <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        result: List[str] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            result.append(self.child_ids[idx])
            if len(result) >= top_n:
                break
        return result


_cache: Dict[Tuple[bool, int, bool], BM25Index] = {}
_cache_lock = threading.Lock()


def clear_bm25_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _status_filter(include_superseded: bool) -> Optional[models.Filter]:
    if is_versioning_enabled() and not include_superseded:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="status", match=models.MatchValue(value="current")
                )
            ]
        )
    return None


def build_bm25_index(client: Any, include_superseded: bool = False) -> BM25Index:
    query_filter = _status_filter(include_superseded)
    child_ids: List[str] = []
    parent_by_child: Dict[str, str] = {}
    text_by_child: Dict[str, str] = {}
    tokenized_corpus: List[List[str]] = []
    offset = None
    while True:
        scroll_result = client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            scroll_filter=query_filter,
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points = scroll_result[0] if isinstance(scroll_result, tuple) else scroll_result.points
        if not points:
            break
        for pt in points:
            payload = pt.payload or {}
            text = payload.get("text")
            if not text:
                logger.warning(f"BM25: child point {pt.id} has no text in payload; skipping")
                continue
            child_id = str(payload.get("child_id") or pt.id)
            child_ids.append(child_id)
            text_by_child[child_id] = str(text)
            if payload.get("parent_id"):
                parent_by_child[child_id] = str(payload["parent_id"])
            tokenized_corpus.append(tokenize(str(text)))
        offset = scroll_result[1] if isinstance(scroll_result, tuple) else scroll_result.next_page_offset
        if offset is None:
            break
    return BM25Index(child_ids, parent_by_child, tokenized_corpus, text_by_child)


def get_bm25_index(client: Any, include_superseded: bool = False) -> BM25Index:
    key = (bool(include_superseded), get_corpus_version(), bool(is_versioning_enabled()))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    index = build_bm25_index(client, include_superseded=include_superseded)
    with _cache_lock:
        _cache[key] = index
    return index
