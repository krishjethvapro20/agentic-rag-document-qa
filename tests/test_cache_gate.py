import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import check_cache_gate as gate  # noqa: E402

GOOD = {"n_paraphrase": 20, "n_near_miss": 20, "false_hits": 0, "false_hit_questions": [], "paraphrase_hits": 17, "errors": 0}


def _failed(s):
    return [name for name, ok, _ in gate.evaluate(s) if not ok]


def test_good_summary_passes():
    assert _failed(GOOD) == []


def test_each_floor_is_enforced():
    s = copy.deepcopy(GOOD); s["false_hits"] = 1; s["false_hit_questions"] = ["x"]
    assert _failed(s) == ["no near-miss question was served a wrong cached answer"]
    s = copy.deepcopy(GOOD); s["paraphrase_hits"] = 14
    assert _failed(s) == ["paraphrases are mostly recognised"]
    s = copy.deepcopy(GOOD); s["errors"] = 2
    assert _failed(s) == ["no errors in the run"]
    s = copy.deepcopy(GOOD); s["n_near_miss"] = 19
    assert _failed(s) == ["20 near-miss pairs were run"]


def test_saved_real_results_pass():
    path = ROOT / "eval" / "results" / "cache_eval.json"
    if not path.exists():
        return
    assert _failed(json.loads(path.read_text(encoding="utf-8"))["summary"]) == []
