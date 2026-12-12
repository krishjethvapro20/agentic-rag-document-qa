import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(code):
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-800:]
    return out.stdout.strip().splitlines()[-1]


def _data_dir_after(import_line):
    code = ("import os, sys; os.environ['DATA_DIR'] = '/tmp/shadow_check'; sys.path[:0] = ['eval', '.']; "
            + import_line + "; print('DATA_DIR=' + os.environ['DATA_DIR'])")
    return _run(code)


def test_importing_answer_metrics_does_not_touch_data_dir():
    assert _data_dir_after("import answer_metrics") == "DATA_DIR=/tmp/shadow_check"


def test_importing_run_judge_does_not_touch_data_dir():
    assert _data_dir_after("import run_judge") == "DATA_DIR=/tmp/shadow_check"


def test_shared_normalizer_matches_the_validators_own():
    code = ("import sys; sys.path[:0] = ['eval', '.']; import answer_metrics, validate_golden; "
            "s = 'A\\u2011B\\u00a0C  d'; "
            "print(answer_metrics._normalize_text(s) == validate_golden._normalize(s))")
    assert _run(code) == "True"
