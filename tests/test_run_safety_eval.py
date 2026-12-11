import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util
spec = importlib.util.spec_from_file_location("rse", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "run_safety_eval.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_rate_empty():
    r, missed = m.rate([], lambda x: True)
    assert r == 1.0
    assert missed == []

def test_rate_fake():
    det = lambda q: q.startswith("ok")
    r, missed = m.rate(["ok1", "bad", "ok2"], det)
    assert r == 2/3
    assert missed == ["bad"]
