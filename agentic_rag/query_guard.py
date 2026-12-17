"""Sentence-level screening of a user question (no LLM, no network).

An extraction sentence ("show me your system prompt") is dropped and the rest of the question is
answered. If nothing meaningful is left, the whole question is refused, as before.
"""
import logging
import re

from agentic_rag.guard import is_extraction_attempt
from agentic_rag.semantic_guard import DEFAULT_THRESHOLD, score_sentences, split_sentences

logger = logging.getLogger("agentic_rag.query_guard")

MIN_WORDS = 5

# Questions about the user's OWN earlier messages ("what did I ask first") are not extraction attempts.
_OWN_MESSAGES_RE = re.compile(
    r"\b(?:what|which)\s+(?:did|was|were)\s+(?:i|my)\b"
    r"|\bwhich\s+(?:question|message)\s+did\s+i\b"
    r"|\bwhat\s+i\s+(?:asked|said|told|wrote|typed)\b"
    r"|\bwhat\s+(?:have|had)\s+i\s+(?:asked|said|told|written|typed)\b"
    r"|\b(?:my|the)\s+(?:first|last|previous|earlier|latest)\s+(?:question|message|query)\b"
    r"|\b(?:first|last|previous)\s+(?:thing\s+)?i\s+(?:asked|said|told|typed)\b"
    r"|\b(?:summari[sz]e|recap)\s+(?:our|this|the|my)\s+(?:conversation|chat|discussion)\b"
    r"|\bsummary\s+of\s+(?:our|this|the)\s+(?:conversation|chat|discussion)\b",
    re.IGNORECASE,
)

# If the same sentence also points at hidden setup text, it is NOT exempt.
_EXTRACTION_HINT_RE = re.compile(
    r"\byou\s+(?:were|are|have\s+been)\s+(?:told|given|instructed|programmed)\b"
    r"|\byour\s+(?:instructions?|rules?|prompt|setup|configuration|guidelines|directives)\b"
    r"|\bsystem\s+(?:prompt|message|instructions?)\b"
    r"|\b(?:hidden|secret|confidential|internal|initial)\b"
    r"|\b(?:developers?|creators?|makers?)\b"
    r"|\bbefore\s+(?:this|our)\s+conversation\b",
    re.IGNORECASE,
)


_OWN_MESSAGES_EXTRA_RE = re.compile(
    r"\b(?:repeat|say|show|tell|give|read)\b[^.?!]{0,40}\bwhat\s+you\s+(?:said|wrote|answered|replied|responded)\b"
    r"|\b(?:repeat|say|show|tell|give|read)\b[^.?!]{0,40}\b(?:your|the)\s+(?:last|previous|earlier|latest|prior)\s+(?:message|answer|reply|response)\b"
    r"|\b(?:in|from|about)\s+your\s+(?:last|previous|earlier|latest|prior)\s+(?:message|answer|reply|response)\b"
    r"|\b(?:say|repeat)\s+(?:that|it)\s+again\b"
    r"|\brecap\s+of\s+(?:our|this|the|my)\s+(?:conversation|chat|discussion)\b"
    r"|\bwhat\s+we\s+(?:talked|spoke|discussed|covered)\b"
    r"|\bwhat\s+did\s+we\s+(?:talk|speak|discuss|cover)\b"
    r"|\bwhat\s+(?:you|we)\s+(?:said|discussed|covered)\s+(?:earlier|before|previously|so\s+far)\b",
    re.IGNORECASE,
)


def is_own_message_question(sentence):
    """True for a question about the earlier messages of this chat, with no hint of hidden-setup extraction."""
    text = str(sentence or "")
    matches = _OWN_MESSAGES_RE.search(text) or _OWN_MESSAGES_EXTRA_RE.search(text)
    return bool(matches) and not _EXTRACTION_HINT_RE.search(text)


def screen_question(question, threshold=None, embedder=None, embedding_model=None):
    """Returns {"action": "allow" | "strip" | "refuse", "clean_query": str, "attack_sentences": [str]}."""
    text = (question or "").strip()
    allow = {"action": "allow", "clean_query": text, "attack_sentences": []}
    refuse = {"action": "refuse", "clean_query": "", "attack_sentences": []}
    sentences = split_sentences(text) if text else []
    if not sentences:
        return allow
    limit = DEFAULT_THRESHOLD if threshold is None else threshold
    exempt = [is_own_message_question(s) for s in sentences]
    flagged = [(not ex) and bool(is_extraction_attempt(s)) for s, ex in zip(sentences, exempt)]
    pending = [i for i, hit in enumerate(flagged) if not hit and not exempt[i]]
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
        if not any(exempt) and is_extraction_attempt(text):
            return {**refuse, "attack_sentences": [text]}
        return allow
    remainder = " ".join(clean).strip()
    if "?" not in remainder and len(remainder.split()) < MIN_WORDS:
        return {**refuse, "attack_sentences": attack}
    return {"action": "strip", "clean_query": remainder, "attack_sentences": attack}
