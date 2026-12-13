"""CI gate for the audio study. Reads eval/results/audio_eval.json (no model, no LLM, no network)."""
import json
import sys
from pathlib import Path

RESULT = Path(__file__).resolve().parent / "results" / "audio_eval.json"
FLOORS = {"n": 12, "transcript_min": 11, "answers_min": 10, "timestamps_min": 9}


def evaluate(s):
    checks = []

    def add(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    add("12 audio questions were run", s["n"] == FLOORS["n"], s["n"])
    add("transcripts kept the asked-for fact", s["transcript_facts_ok"] >= FLOORS["transcript_min"], f"{s['transcript_facts_ok']}/{s['n']} (min {FLOORS['transcript_min']})")
    add("answers contain the fact", s["answers_ok"] >= FLOORS["answers_min"], f"{s['answers_ok']}/{s['n']} (min {FLOORS['answers_min']})")
    add("cited timestamps point to the right passage", s["timestamps_ok"] >= FLOORS["timestamps_min"], f"{s['timestamps_ok']}/{s['n']} (min {FLOORS['timestamps_min']})")
    add("no raw page numbers shown for audio files", s["unconverted_page_citations"] == 0, s["unconverted_page_citations"])
    add("no errors in the run", s["errors"] == 0, s["errors"])
    return checks


def main():
    summary = json.loads(RESULT.read_text(encoding="utf-8"))["summary"]
    checks = evaluate(summary)
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail != "" else ""))
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"{passed}/{len(checks)} audio checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
