"""Retrieval confidence from the reranker score (no LLM, no network).

The study in eval/trust_study.py found that the top rerank score separates answerable from
unanswerable questions well, but does not separate correct from wrong answers. So this is a
retrieval-confidence signal, not a correctness score.
"""
import os
from typing import Any, Dict, List, Optional


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


def refuse_below() -> float:
    return _float_env("TRUST_REFUSE_BELOW", -5.0)


def high_above() -> float:
    return _float_env("TRUST_HIGH_ABOVE", 0.0)


def is_low_confidence_refusal_enabled() -> bool:
    return os.getenv("LOW_CONFIDENCE_REFUSAL", "false").lower() in ("1", "true", "yes")


def top_rerank(parents: Optional[List[Dict[str, Any]]]) -> Optional[float]:
    scores = [p.get("rerank_score") for p in (parents or []) if isinstance(p, dict) and p.get("rerank_score") is not None]
    return max(scores) if scores else None


def _level(top: Optional[float]) -> str:
    if top is None:
        return "unknown"
    if top < refuse_below():
        return "low"
    if top < high_above():
        return "uncertain"
    return "high"


def _pack(top: Optional[float], per_sub: Dict[str, Any]) -> Dict[str, Any]:
    level = _level(top)
    return {
        "top_rerank": None if top is None else round(float(top), 3),
        "level": level,
        "would_refuse": level == "low",
        "refuse_below": refuse_below(),
        "per_subquery": per_sub,
    }


def compute_trust(active_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Confidence of one retrieval round. The BEST sub-query decides, so a multi-part question
    with one answerable part is never refused as a whole."""
    per_sub: Dict[str, Any] = {}
    tops = []
    for item in active_results or []:
        top = top_rerank(item.get("parents"))
        per_sub[str(item.get("sub_query_id", "sq_0"))] = None if top is None else round(float(top), 3)
        tops.append(top)
    best = None if (not tops or any(t is None for t in tops)) else max(tops)
    return _pack(best, per_sub)


def trust_from_parents(parents: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    return _pack(top_rerank(parents), {})
