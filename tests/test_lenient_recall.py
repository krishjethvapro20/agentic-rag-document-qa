import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
from lenient_recall import fact_present_lenient, recall_lenient


def test_paraphrase_is_accepted():
    assert fact_present_lenient("longer than 4 consecutive days", "A note is needed when absences exceed four consecutive days")
    assert fact_present_lenient("up to 5 personal devices", "Employees may register up to five personal devices")
    assert fact_present_lenient("Firewall administrator approval", "It must be approved by the firewall administrator")


def test_wrong_number_is_rejected():
    assert not fact_present_lenient("up to 5 personal devices", "Employees may register up to 3 personal devices")
    assert not fact_present_lenient("over $60", "Receipts are required for any expense that exceeds $25")


def test_over_under_flip_is_rejected():
    assert not fact_present_lenient("over $60", "Receipts are needed for expenses under $60")


def test_recall_math():
    assert recall_lenient([], "anything") == 1.0
    assert recall_lenient(["up to 8 days", "10 days of sick leave"], "You may carry forward up to 8 days") == 0.5
    assert recall_lenient(["up to 8 days"], "") == 0.0
