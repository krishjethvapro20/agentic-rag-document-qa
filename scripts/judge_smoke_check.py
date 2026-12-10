"""Smoke check for the LLM judge (Phase 5c-3a).

Makes 4 real Groq calls via make_gateway_invoke. Run manually; no PYTHONPATH needed.
Do NOT run as part of the test suite.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from llm_judge import (  # noqa: E402
    judge_correctness,
    judge_faithfulness,
    make_gateway_invoke,
)

CONTEXT = "Employees receive 21 days of annual leave."
QUESTION = "How many days of annual leave?"
FACTS = ["21 days"]


class _RawCapture:
    """Wraps invoke_fn and remembers the last raw output."""

    def __init__(self, invoke_fn):
        self._invoke_fn = invoke_fn
        self.last_raw = None

    def __call__(self, prompt: str) -> str:
        self.last_raw = self._invoke_fn(prompt)
        return self.last_raw


def _run(name, expected, actual, raw):
    matched = actual.get("verdict") == expected
    raw_note = ""
    if actual.get("verdict") == "error" and raw:
        raw_note = f" | RAW: {raw}"
    print(f"{name}: expected={expected} actual={actual.get('verdict')} "
          f"{'PASS' if matched else 'FAIL'} | reason={actual.get('reason')}{raw_note}")
    return matched


def main():
    invoke_fn = make_gateway_invoke("judge_smoke")
    capture = _RawCapture(invoke_fn)

    matched = 0
    total = 0

    # 1. faithfulness -> should PASS
    total += 1
    result = judge_faithfulness("You get 21 days of annual leave.", [CONTEXT], capture)
    matched += _run("faithfulness-pass", "pass", result, capture.last_raw)

    # 2. faithfulness -> should FAIL
    total += 1
    result = judge_faithfulness("You get 30 days of annual leave.", [CONTEXT], capture)
    matched += _run("faithfulness-fail", "fail", result, capture.last_raw)

    # 3. correctness -> should PASS
    total += 1
    result = judge_correctness(QUESTION, "You get 21 days.", FACTS, capture)
    matched += _run("correctness-pass", "pass", result, capture.last_raw)

    # 4. correctness -> should FAIL
    total += 1
    result = judge_correctness(QUESTION, "You get 15 days.", FACTS, capture)
    matched += _run("correctness-fail", "fail", result, capture.last_raw)

    print(f"{matched}/{total} matched")

    # Print max_tokens used by make_gateway_invoke (from source).
    import inspect
    src = inspect.getsource(make_gateway_invoke)
    for line in src.splitlines():
        if "max_tokens" in line:
            print(f"make_gateway_invoke max_tokens: {line.strip()}")


if __name__ == "__main__":
    main()
