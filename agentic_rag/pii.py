"""Output PII redaction: masks emails, phone numbers and card numbers in answers.

Regex only. No LLM or network calls. Cards are masked only when the Luhn check passes.
"""

import logging
import os
import re

logger = logging.getLogger("agentic_rag.pii")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ \u00a0\u202f\u2007\u2009\u2010-\u2015\u2212-]?){12,18}\d(?!\d)")
PHONE_RES = [
    # Indian mobile number with a country code in any common form: 91 98765 43210, (+91) 98765 43210
    re.compile(r"(?<![\w$])\(?\+?91\)?[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]?[6-9]\d{4}[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]?\d{5}(?!\d)"),
    # Indian mobile number with a leading trunk zero: 098765 43210
    re.compile(r"(?<![\w$.])0[6-9]\d{4}[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]?\d{5}(?!\d)"),
    # International: +91 98765 43210, +1 (555) 123-4567, +44 20 7946 0958
    re.compile(r"(?<![\w+])\+\d{1,3}[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]?\(?\d{1,4}\)?(?:[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]?\d{2,5}){2,4}(?!\d)"),
    # 555-123-4567 and (555) 123-4567
    re.compile(r"(?<![\w$])\(?\d{3}\)?[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]\d{3}[ \u00a0\u202f\u2007\u2009.\u2010-\u2015\u2212-]\d{4}(?!\d)"),
    # Indian mobile, plain 10 digits
    re.compile(r"(?<![\d.$])[6-9]\d{9}(?!\d)"),
    # Indian mobile with a split: 98765-43210
    re.compile(r"(?<![\w$.])[6-9]\d{4}[ \u00a0\u202f\u2007\u2009\u2010-\u2015\u2212-]\d{5}(?!\d)"),
    # Indian landline with an STD code: 022 2345 6789, 022-23456789, (022) 23456789, 0120-4567890
    re.compile(r"(?<![\w$.+])\(?0\d{2,4}\)?[ \u00a0\u202f\u2010-\u2015\u2212-]?\d{3,4}[ \u00a0\u202f\u2010-\u2015\u2212-]?\d{4}(?!\d)(?![ \u00a0\u202f-]\d{3})"),
]


def is_pii_redaction_enabled() -> bool:
    return os.getenv("PII_REDACTION", "true").lower() in ("true", "1", "yes")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_pii(text):
    """Returns (redacted_text, counts) where counts has the keys email, phone and card."""
    counts = {"email": 0, "phone": 0, "card": 0}
    if not text:
        return text, counts
    try:
        out, counts["email"] = EMAIL_RE.subn("[email removed]", text)

        def _card(match):
            digits = re.sub(r"\D", "", match.group(0))
            if 13 <= len(digits) <= 19 and _luhn_ok(digits):
                counts["card"] += 1
                return "[card number removed]"
            return match.group(0)

        out = CARD_RE.sub(_card, out)
        for pattern in PHONE_RES:
            out, found = pattern.subn("[phone removed]", out)
            counts["phone"] += found
        return out, counts
    except Exception as exc:
        logger.warning("PII redaction failed; returning text unchanged: %s", exc)
        return text, {"email": 0, "phone": 0, "card": 0}
