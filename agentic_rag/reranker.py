"""Cross-encoder reranker: lazy-loaded sentence_transformers.CrossEncoder singleton."""

import os
import logging
import threading
from typing import Any, Optional

logger = logging.getLogger("agentic_rag.reranker")

_reranker_instance: Optional[Any] = None
_reranker_model_name: Optional[str] = None
_reranker_lock = threading.Lock()


def _model_name() -> str:
    return os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


def get_reranker() -> Any:
    global _reranker_instance, _reranker_model_name
    model_name = _model_name()
    if _reranker_instance is None or _reranker_model_name != model_name:
        with _reranker_lock:
            model_name = _model_name()
            if _reranker_instance is None or _reranker_model_name != model_name:
                from sentence_transformers import CrossEncoder

                logger.info(f"Loading reranker model: {model_name}")
                _reranker_instance = CrossEncoder(model_name)
                _reranker_model_name = model_name
    return _reranker_instance
