import pytest

from agentic_rag.pii import redact_pii


@pytest.mark.parametrize("text", [
    "Call 022 2345 6789",
    "Call 022-23456789",
    "Call (022) 23456789",
    "Office: 0120-4567890",
    "Bangalore 080 2345 6789 is the desk",
])
def test_landline_with_std_code_is_masked(text):
    out, counts = redact_pii(text)
    assert counts["phone"] == 1
    assert "[phone removed]" in out


@pytest.mark.parametrize("text", [
    "The rate is 0.60 per mile",
    "Dates 2026-01-05 to 2026-01-19",
    "Policy HR-0412-2024 applies",
    "Up to 5 personal devices and a $2,000 equipment budget",
    "Room 0412 on floor 4",
])
def test_ordinary_numbers_are_not_masked(text):
    out, counts = redact_pii(text)
    assert counts["phone"] == 0
    assert out == text
