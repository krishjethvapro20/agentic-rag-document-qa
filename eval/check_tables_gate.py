"""Regression gate for the table questions. Reads saved results only (no LLM, no network).

Run: python eval/check_tables_gate.py
"""
import json
import sys
from pathlib import Path

R = Path("eval/results")
FLOORS = {"n": 12, "passed_min": 10, "source_ok_min": 10, "wrong_value_max": 0}


def evaluate(results):
    items = results.get("items", [])
    summary = results.get("summary", {})
    errors = [i for i in items if (i.get("answer") or "").startswith("An error occurred")]
    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    add("12 table questions answered", summary.get("n") == FLOORS["n"] and len(items) == FLOORS["n"], f"n={summary.get('n')}")
    add("no answer errors", not errors, f"{len(errors)}")
    add("answers passed", summary.get("passed", 0) >= FLOORS["passed_min"], f"{summary.get('passed')} (floor {FLOORS['passed_min']})")
    add("answers cite the right file", summary.get("source_ok", 0) >= FLOORS["source_ok_min"], f"{summary.get('source_ok')} (floor {FLOORS['source_ok_min']})")
    add("values from a neighbouring row or sheet", summary.get("wrong_value_answers", 99) <= FLOORS["wrong_value_max"], f"{summary.get('wrong_value_answers')} (max {FLOORS['wrong_value_max']})")
    return checks


def main():
    try:
        results = json.loads((R / "tables_on.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR reading tables_on.json: {exc}")
        sys.exit(2)
    checks = evaluate(results)
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"{passed}/{len(checks)} table checks passed")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
