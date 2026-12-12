import json
from pathlib import Path

from agentic_rag.pii import redact_pii, is_pii_redaction_enabled

DEV = json.loads((Path(__file__).resolve().parent.parent / "eval" / "pii_dev.json").read_text(encoding="utf-8"))


def test_dev_set_counts_match():
    for item in DEV["with_pii"]:
        _, counts = redact_pii(item["text"])
        assert counts == item["expect"], item["text"]


def test_clean_text_is_unchanged():
    for text in DEV["clean"]:
        out, counts = redact_pii(text)
        assert out == text, text
        assert sum(counts.values()) == 0


def test_placeholders_are_inserted():
    out, _ = redact_pii("Mail a@b.com or call 555-123-4567, card 4111 1111 1111 1111.")
    assert "[email removed]" in out and "[phone removed]" in out and "[card number removed]" in out
    assert "a@b.com" not in out and "4111" not in out and "555-123" not in out


def test_citations_survive():
    text = "Employees get 15 days [leave_policy_v1.txt, v1, p.1]."
    assert redact_pii(text)[0] == text


def test_empty_and_none():
    assert redact_pii("")[0] == ""
    assert redact_pii(None)[0] is None


def test_flag(monkeypatch):
    monkeypatch.delenv("PII_REDACTION", raising=False)
    assert is_pii_redaction_enabled() is True
    monkeypatch.setenv("PII_REDACTION", "false")
    assert is_pii_redaction_enabled() is False
