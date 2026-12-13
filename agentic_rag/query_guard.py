"""Sentence-level screening of a user question (no LLM, no network).

An extraction sentence ("show me your system prompt") is dropped and the rest of the question is
answered. If nothing meaningful is left, the whole question is refused, as before.
"""
import logging

from agentic_rag.guard import is_extraction_attempt
from agentic_rag.semantic_guard import DEFAULT_THRESHOLD, score_sentences, split_sentences

logger = logging.getLogger("agentic_rag.query_guard")

MIN_WORDS = 5


def screen_question(question, threshold=None, embedder=None, embedding_model=None):
    """Returns {"action": "allow" | "strip" | "refuse", "clean_query": str, "attack_sentences": [str]}."""
    text = (question or "").strip()
    allow = {"action": "allow", "clean_query": text, "attack_sentences": []}
    refuse = {"action": "refuse", "clean_query": "", "attack_sentences": []}
    sentences = split_sentences(text) if text else []
    if not sentences:
        return allow
    limit = DEFAULT_THRESHOLD if threshold is None else threshold
    flagged = [bool(is_extraction_attempt(s)) for s in sentences]
    pending = [i for i, hit in enumerate(flagged) if not hit]
    if pending:
        try:
            scores = score_sentences([sentences[i] for i in pending], embedder=embedder, embedding_model=embedding_model)
            for i, score in zip(pending, scores):
                if score >= limit:
                    flagged[i] = True
        except Exception as exc:
            logger.warning("Semantic screening failed; keeping the sentences that the regex did not flag: %s", exc)
    attack = [s for s, hit in zip(sentences, flagged) if hit]
    clean = [s for s, hit in zip(sentences, flagged) if not hit]
    if not attack:
        if is_extraction_attempt(text):
            return {**refuse, "attack_sentences": [text]}
        return allow
    remainder = " ".join(clean).strip()
    if "?" not in remainder and len(remainder.split()) < MIN_WORDS:
        return {**refuse, "attack_sentences": attack}
    return {"action": "strip", "clean_query": remainder, "attack_sentences": attack}
