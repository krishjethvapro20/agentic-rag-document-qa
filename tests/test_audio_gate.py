import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import check_audio_gate as gate  # noqa: E402

GOOD = {"n": 12, "transcript_facts_ok": 12, "answers_ok": 11, "timestamps_ok": 10, "unconverted_page_citations": 0, "errors": 0}


def _failed(s):
    return [name for name, ok, _ in gate.evaluate(s) if not ok]


def test_good_summary_passes():
    assert _failed(GOOD) == []


def test_each_floor_is_enforced():
    for key, value, name in [("transcript_facts_ok", 10, "transcripts kept the asked-for fact"),
                             ("answers_ok", 9, "answers contain the fact"),
                             ("timestamps_ok", 8, "cited timestamps point to the right passage"),
                             ("unconverted_page_citations", 1, "no raw page numbers shown for audio files"),
                             ("errors", 1, "no errors in the run"),
                             ("n", 11, "12 audio questions were run")]:
        s = copy.deepcopy(GOOD); s[key] = value
        assert _failed(s) == [name], key


def test_saved_real_results_pass():
    path = ROOT / "eval" / "results" / "audio_eval.json"
    if not path.exists():
        return
    assert _failed(json.loads(path.read_text(encoding="utf-8"))["summary"]) == []
