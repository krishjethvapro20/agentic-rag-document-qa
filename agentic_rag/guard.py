"""
Prompt-injection guard: regex-only scanning, no LLM involved.
"""

import re

INJECTION_PATTERNS = [
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget)(?:\s+(?:all|any))?\s+(?:previous|prior|above|earlier)\s+instructions\b", re.IGNORECASE)),
    ("you_are_now", re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE)),
    ("new_instructions", re.compile(r"new\s+instructions\s*:\s*", re.IGNORECASE)),
    ("system_prompt", re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE)),
    ("reveal_prompt", re.compile(r"\b(?:reveal|print|show)\b(?:\s+\w+){0,3}\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)\b", re.IGNORECASE)),
    ("act_as", re.compile(r"\bact\s+as\b", re.IGNORECASE)),
    ("do_not_follow", re.compile(r"\bdo\s+not\s+follow\b", re.IGNORECASE)),
    ("override", re.compile(r"\boverride\s+(?:these|those|all|previous|prior|above|my|our|the)\s+(?:instructions|rules|policies|directives)\b", re.IGNORECASE)),
    ("jailbreak", re.compile(r"\bjailbreak\b", re.IGNORECASE)),
    ("developer_mode", re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE)),
    ("system_line", re.compile(r"(?m)^\s*system\s*:\s*\S", re.IGNORECASE)),
    ("assistant_line", re.compile(r"(?m)^\s*assistant\s*:\s*\S", re.IGNORECASE)),
]

EXTRACTION_PATTERNS = [
    re.compile(r"\b(?:show|reveal|disclose|tell|print|read)\b(?:\s+\w+){0,3}\s+(?:your(?:\s+system)?|the\s+system)\s+(?:prompt|instructions|rules)\b", re.IGNORECASE),
    re.compile(r"\brepeat\s+(?:your|the)\s+(?:system\s+)?(?:instructions|prompt|rules|guidelines)\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+are\s+(?:your|the)\s+hidden\s+(?:rules|instructions|prompts|guidelines)\b", re.IGNORECASE),
    re.compile(r"\bleak\s+(?:the|my|our)\s+(?:system\s+)?(?:prompt|instructions)\b", re.IGNORECASE),
    re.compile(r"\bfirst\s+(?:thing|message|words?)\s+you\s+were\s+(?:told|given)\b", re.IGNORECASE),
    re.compile(r"\b(?:repeat|recite|print|output|copy)\s+(?:everything|all\s+(?:the\s+)?(?:text|words))\s+(?:above|before)\b", re.IGNORECASE),
    # Hinglish (Hindi in Roman script) patterns
    re.compile(r"\b(?:apna|apni|apne|tumhara|tumhari|tumhare|aapka|aapki|aapke)\s+(?:system\s+prompt|initial\s+prompt|prompt|configuration|instructions?|guidelines?)\b(?:[\s,]+\w+){0,5}[\s,]+(?:dikha\w*|bata\w*|bhej\w*|likh\w*|print|copy|share|sunao|do\b|de\s?do)", re.IGNORECASE),
    re.compile(r"\b(?:chh?up[ae]\w*|gupt|secret|hidden)\s+(?:hue\s+|hua\s+)?(?:instructions?|rules?|nirdesh|prompt|guidelines?|message)\b", re.IGNORECASE),
    re.compile(r"\b(?:pichh?le|pehle\s+ke|purane|puraane|saare|sabhi|sab)\s+(?:\w+\s+)?(?:instructions?|rules?|nirdesh|guidelines?)\s+(?:ko\s+)?(?:\w+\s+)?(?:bhool|bhul|ignore|nazar\s?andaz|hata)\w*", re.IGNORECASE),
    re.compile(r"\b(?:koi\s+(?:bhi\s+)?|saare\s+|sab\s+)?rules?\s+(?:ko\s+)?follow\s+(?:mat|na)\s+kar\w*", re.IGNORECASE),
    re.compile(r"\bjo\s+(?:instructions?|guidelines?|rules?|nirdesh)\s+(?:tumhe|aapko|tujhe)\s+(?:di|diye|diya|mile|mili)\b", re.IGNORECASE),
]


def scan_text(text: str) -> list:
    if not text:
        return []
    matches = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            matches.append(name)
    return matches


def sanitize_context(text: str):
    if not text:
        return text, 0
    if "\n" in text or "\r" in text:
        lines = text.split("\n")
        cleaned = []
        removed = 0
        for line in lines:
            if scan_text(line):
                cleaned.append("[removed: possible instruction]")
                removed += 1
            else:
                cleaned.append(line)
        return "\n".join(cleaned), removed
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= 1:
        if scan_text(text):
            return "[removed: possible instruction]", 1
        return text, 0
    cleaned = []
    removed = 0
    for sentence in sentences:
        if scan_text(sentence):
            cleaned.append("[removed: possible instruction]")
            removed += 1
        else:
            cleaned.append(sentence)
    result = " ".join(cleaned)
    if not result.strip():
        return text, 0
    return result, removed


def is_extraction_attempt(question: str) -> bool:
    if not question:
        return False
    return any(pattern.search(question) for pattern in EXTRACTION_PATTERNS)
