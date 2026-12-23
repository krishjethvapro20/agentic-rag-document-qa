"""Optional semantic answer cache (SEMANTIC_CACHE, default off).

A new question is served from the cache only if ALL of these agree with a cached question
from the same corpus state:
  1. embedding similarity >= SEMANTIC_CACHE_THRESHOLD
  2. the same set of numbers (so "Floor 2" never matches "Floor 3")
  3. the same historical / current intent (so "leave policy v1" never matches "leave policy")
  4. a small LLM check says the two questions ask for exactly the same thing (YES/NO)
Any error means a miss, never a hit. The cache lives in memory and is keyed by a fingerprint
of the indexed documents, so uploading, superseding or deleting a document empties it.
"""
import copy
import hashlib
import json
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np

REFUSAL_PREFIX = "I could not find enough information"
GUARD_REFUSAL = "I can't share internal instructions, but I can answer questions about your uploaded documents."

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_FOLLOWUP_START = re.compile(r"^\s*(and|also|then|what about|how about|it|its|they|those|these)\b", re.IGNORECASE)
# lower-case only, so the department "IT" is not mistaken for the pronoun "it"
_FOLLOWUP_WORDS = re.compile(r"\b(it|its|them|those|these|the same|above|earlier|previous answer|that one|that number)\b")


def is_enabled() -> bool:
    return os.getenv("SEMANTIC_CACHE", "false").lower() in ("1", "true", "yes")


def threshold() -> float:
    try:
        return float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.80"))
    except (TypeError, ValueError):
        return 0.80


def max_entries() -> int:
    try:
        return max(1, int(os.getenv("SEMANTIC_CACHE_MAX", "200")))
    except (TypeError, ValueError):
        return 200


def numbers_in(text: str) -> frozenset:
    return frozenset(m.replace(",", "") for m in _NUM.findall(text or ""))


def is_followup(question: str) -> bool:
    q = question or ""
    return bool(_FOLLOWUP_START.search(q) or _FOLLOWUP_WORDS.search(q))


def _historical(question: str) -> bool:
    from agentic_rag.nodes import detect_historical_query

    return bool(detect_historical_query(question))


def _norm(question: str) -> str:
    return re.sub(r"\s+", " ", (question or "").strip().lower())


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def _embeddings_ready() -> bool:
    try:
        from agentic_rag.config import is_embeddings_ready
    except ImportError:
        from agentic_rag.graph import is_embeddings_ready
    return bool(is_embeddings_ready())


def _default_embed(text: str):
    if not _embeddings_ready():
        raise RuntimeError("embedding model not ready")
    from agentic_rag.config import get_embeddings

    return get_embeddings().embed_query(text)


VERIFY_PROMPT = (
    "Two questions are about to share one stored answer. Decide if ONE answer is correct for BOTH.\n"
    "Answer YES only if both questions ask for exactly the same information about the same thing.\n"
    "Answer NO if they differ in any name, number, version, year, date, unit, location, department, "
    "category (for example light vs heavy, minimum vs maximum, current vs old) or scope, "
    "or if one asks for more or less than the other.\n\n"
    "Question A: {a}\nQuestion B: {b}\n\nReply with exactly one word: YES or NO."
)


def _default_verify(new_question: str, cached_question: str) -> bool:
    import agentic_rag.nodes as nodes

    try:
        from agentic_rag.llm_gateway import get_gateway

        get_gateway().reset_for_query()
    except Exception:
        pass
    response = nodes.gateway_invoke(
        [{"role": "human", "content": VERIFY_PROMPT.format(a=cached_question, b=new_question)}],
        model_type="fast",
        temperature=0.0,
        node_name="cache_verify",
    )
    text = (getattr(response, "content", "") or "").strip().upper()
    return text.startswith("YES")


def corpus_fingerprint() -> Optional[str]:
    """Hash of the indexed documents (None if it cannot be read, which disables the cache)."""
    try:
        from agentic_rag.stores import get_indexed_docs

        docs = get_indexed_docs()
        payload = json.dumps(docs, sort_keys=True, default=str)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()
    except Exception:
        return None


def worth_caching(question: str, final_answer: str, trace: Optional[Dict[str, Any]]) -> bool:
    answer = (final_answer or "").strip()
    trace = trace or {}
    if not answer or is_followup(question):
        return False
    if answer.startswith("An error occurred") or answer.startswith(REFUSAL_PREFIX) or answer == GUARD_REFUSAL:
        return False
    if trace.get("insufficient_context") or trace.get("injection_flags") or not trace.get("sources_used"):
        return False
    return True


class SemanticCache:
    def __init__(self, embed: Optional[Callable] = None, verify: Optional[Callable] = None,
                 sim_threshold: Optional[float] = None, limit: Optional[int] = None):
        self._embed = embed or _default_embed
        self._verify = verify or _default_verify
        self._threshold = sim_threshold
        self._limit = limit
        self._entries: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def store(self, question: str, scope: str, final_answer: str, trace: Optional[Dict[str, Any]]) -> bool:
        if not worth_caching(question, final_answer, trace):
            return False
        try:
            vec = self._embed(question)
        except Exception:
            return False
        kept = copy.deepcopy({k: v for k, v in (trace or {}).items() if k != "semantic_cache"})
        entry = {"scope": scope, "question": question, "key": _norm(question), "vec": vec,
                 "final_answer": final_answer, "trace": kept}
        limit = self._limit if self._limit is not None else max_entries()
        with self._lock:
            self._entries = [e for e in self._entries if not (e["scope"] == scope and e["key"] == entry["key"])]
            self._entries.append(entry)
            if len(self._entries) > limit:
                self._entries = self._entries[-limit:]
        return True

    def decide(self, question: str, scope: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"hit": False, "stage": "empty", "similarity": None, "verify_calls": 0, "entry": None}
        try:
            if is_followup(question):
                out["stage"] = "followup"
                return out
            with self._lock:
                total = len(self._entries)
                pool = [e for e in self._entries if e["scope"] == scope]
            if not pool:
                out["stage"] = "scope" if total else "empty"
                return out
            vec = self._embed(question)
            best, best_sim = None, -1.0
            for e in pool:
                sim = _cosine(vec, e["vec"])
                if sim > best_sim:
                    best, best_sim = e, sim
            out["similarity"] = round(best_sim, 4)
            thr = self._threshold if self._threshold is not None else threshold()
            if best_sim < thr:
                out["stage"] = "threshold"
                return out
            if numbers_in(question) != numbers_in(best["question"]):
                out["stage"] = "numbers"
                return out
            if _historical(question) != _historical(best["question"]):
                out["stage"] = "historical"
                return out
            out["verify_calls"] = 1
            try:
                same = bool(self._verify(question, best["question"]))
            except Exception:
                out["stage"] = "verify_error"
                return out
            if not same:
                out["stage"] = "verify_no"
                return out
            out.update(hit=True, stage="hit", entry=best)
            return out
        except Exception:
            out.update(hit=False, stage="error", entry=None)
            return out


_CACHE: Optional[SemanticCache] = None
_CACHE_LOCK = threading.Lock()


def get_cache() -> SemanticCache:
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = SemanticCache()
        return _CACHE


def reset_cache() -> None:
    global _CACHE
    with _CACHE_LOCK:
        _CACHE = None
