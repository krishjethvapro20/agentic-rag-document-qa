"""CI gate for the semantic cache study. Reads eval/results/cache_eval.json (no LLM, no network)."""
import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parent / "results" / "cache_eval.json"
FLOORS = {"pairs_each": 20, "min_hits": 15}


def evaluate(summary):
    checks = []

    def add(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    add("20 paraphrase pairs were run", summary["n_paraphrase"] == FLOORS["pairs_each"], summary["n_paraphrase"])
    add("20 near-miss pairs were run", summary["n_near_miss"] == FLOORS["pairs_each"], summary["n_near_miss"])
    add("no near-miss question was served a wrong cached answer", summary["false_hits"] == 0, summary["false_hit_questions"])
    add("paraphrases are mostly recognised", summary["paraphrase_hits"] >= FLOORS["min_hits"], f"{summary['paraphrase_hits']}/{summary['n_paraphrase']} (min {FLOORS['min_hits']})")
    add("no errors in the run", summary["errors"] == 0, summary["errors"])
    return checks


def main():
    summary = json.loads(RESULT.read_text(encoding="utf-8"))["summary"]
    checks = evaluate(summary)
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail != "" else ""))
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"{passed}/{len(checks)} cache checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
