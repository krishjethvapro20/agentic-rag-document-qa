import pytest

from agentic_rag.pii import redact_pii


@pytest.mark.parametrize("text", [
    "Call 91 98765 43210",
    "Call (+91) 98765 43210",
    "Call 098765 43210",
    "Call +91 98765 43210",
    "Call 919876543210 now",
])
def test_indian_mobile_variants_are_fully_masked(text):
    out, counts = redact_pii(text)
    assert counts["phone"] == 1
    assert "[phone removed]" in out
    assert "98765" not in out and "43210" not in out
    assert "91 [" not in out and "([" not in out


@pytest.mark.parametrize("text", [
    "Order 123456 was shipped",
    "In 1991 98 people joined",
    "Total 91 units were shipped",
    "The code is 0123 4567",
])
def test_ordinary_numbers_are_left_alone(text):
    out, counts = redact_pii(text)
    assert out == text
    assert counts["phone"] == 0
