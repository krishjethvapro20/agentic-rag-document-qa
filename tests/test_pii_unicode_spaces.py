import pytest

from agentic_rag.pii import redact_pii

PHONES = {
    "no-break space": "+91\u00a098765\u00a043210",
    "narrow no-break space": "+91\u202f98765\u202f43210",
    "thin space": "+91\u200998765\u200943210",
    "non-breaking hyphen": "+91 98765\u201143210",
    "en dash": "+91 98765\u201343210",
    "mixed spaces": "+91\u00a098765 43210",
    "us format with no-break spaces": "(555)\u00a0123\u00a04567",
    "indian split with no-break space": "98765\u00a043210",
}


@pytest.mark.parametrize("name", list(PHONES))
def test_phone_with_special_separators_is_fully_masked(name):
    out, counts = redact_pii("Call " + PHONES[name] + ".")
    assert counts["phone"] >= 1
    assert not any(ch.isdigit() for ch in out), out


def test_card_with_no_break_spaces_is_masked():
    out, counts = redact_pii("Card 4111\u00a01111\u00a01111\u00a01111 on file")
    assert counts["card"] == 1 and "4111" not in out


def test_normal_text_is_left_alone():
    text = "Open 9 am to 6 pm. Employees get 21 days of paid annual leave; the cap is $200 per night; sick\u2011leave is 14 days."
    assert redact_pii(text) == (text, {"email": 0, "phone": 0, "card": 0})
